use crate::config::Config;
use crate::logger::ResetLogger;
use crate::env::InstrumentMeasurements;
use crate::motors::{MotorController, MoveOutcome};
use crate::tuners::{HomeDetail, HomeOutcome, TunerEvent, TunerMove, Tuners};
use anyhow::{Context, Result, bail, ensure};
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
use rosc::{OscMessage, OscPacket, OscType, encoder};
use std::net::UdpSocket;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// The error for a stop that was requested while the motors were moving. The moves didn't
/// finish, but nothing is wrong, so the caller can end training normally.
#[derive(Debug)]
pub struct StopRequested;

impl std::fmt::Display for StopRequested {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "stopped while the motors were moving")
    }
}

impl std::error::Error for StopRequested {}

// Below this RMS there's no usable signal on any pickup
const SILENCE_RMS: f32 = 1e-4;
// A move this large should audibly change the pitch
const PITCH_CHECK_MIN_STEPS: i32 = 100;
const PITCH_CHECK_MIN_CONFIDENCE: f32 = 0.9;
const PITCH_CHECK_CENTS: f32 = 2.0;
// After this many failures in a row, a string that never stalls or a board that doesn't answer is given up on
const MAX_HOME_TRIES: u32 = 3;

/// The real instrument as the environment sees it: turns actions into motor moves and
/// (optionally) feedback gains, and looks after physical resets. SuperCollider runs the
/// feedback itself, so it's only told when to start and what gain to use.
pub struct StringRig {
    tuners: Tuners,
    stop: Arc<AtomicBool>,
    socket: UdpSocket,
    num_strings: usize,
    learn_gain: bool,
    gains: Vec<f32>,
    gain_min: f32,
    gain_max: f32,
    gain_pct_ceiling: f32,
    min_move_steps: u32,
    max_move_steps: u32,
    move_size_exponent: f32,
    freq_pct_ceiling: f32,
    motor_range: Vec<u32>,
    start_extents: Vec<(u32, u32)>,
    home_every_episodes: usize,
    episode_count: usize,
    home_failures: Vec<u32>,
    out_of_use: Vec<bool>,
    rng: StdRng,
    extras: Vec<f32>,
    last_moves: Vec<i32>,
    last_frequencies: Vec<f32>,
    requested_moves: Vec<i32>,
    limited_moves: Vec<bool>,
    motor_events: Vec<String>,
    latest_reset: Option<ResetLogger>,
}

impl StringRig {
    pub fn connect(config: &Config) -> Result<Self> {
        let mut controller = MotorController::connect(&config.motors, config.env.k)?;
        // Everything the boards report, for working out afterwards what a motor did
        let log_folder = std::path::Path::new("stats/motor_logs");
        std::fs::create_dir_all(log_folder).context("failed to create stats/motor_logs")?;
        controller.log_board_lines_to(&log_folder.join(format!("{}.log", chrono::Local::now().format("%Y-%m-%d-%H-%M-%S"))))?;
        Self::new(controller, config)
    }

    pub fn new(controller: MotorController, config: &Config) -> Result<Self> {
        let num_strings = config.env.k;
        let motors = &config.motors;
        ensure!(
            motors.start_extents.len() >= num_strings,
            "start_extents has {} entries for {num_strings} strings",
            motors.start_extents.len()
        );
        ensure!(
            motors.string_gain_min > 0.0 && motors.string_gain_min <= 1.0 && motors.string_gain_max >= 1.0,
            "string gains start at 1.0, so string_gain_min and string_gain_max must include it"
        );
        ensure!(
            motors.min_move_steps > 0 && motors.min_move_steps <= motors.max_move_steps,
            "min_move_steps must be above 0 and no larger than max_move_steps"
        );
        ensure!(motors.move_size_exponent > 0.0, "move_size_exponent must be above 0");
        let stop = controller.cancel_handle();
        let tuners = Tuners::new(controller, motors, num_strings)?;

        let socket = UdpSocket::bind("127.0.0.1:0").context("failed to open a socket for SuperCollider")?;
        socket
            .connect(&motors.supercollider_address)
            .with_context(|| format!("failed to reach SuperCollider at {}", motors.supercollider_address))?;

        let rng = match config.random_seed {
            Some(seed) => StdRng::seed_from_u64(seed + 2),
            None => rand::make_rng(),
        };
        let learn_gain = config.env.learn_string_gain;
        let num_extras = num_strings * if learn_gain { 2 } else { 1 };
        let mut rig = Self {
            tuners,
            stop,
            socket,
            num_strings,
            learn_gain,
            gains: vec![1.0_f32; num_strings],
            gain_min: motors.string_gain_min,
            gain_max: motors.string_gain_max,
            gain_pct_ceiling: config.env.amp_pct_ceiling,
            min_move_steps: motors.min_move_steps,
            max_move_steps: motors.max_move_steps,
            move_size_exponent: motors.move_size_exponent,
            freq_pct_ceiling: config.env.freq_pct_ceiling,
            motor_range: motors.motor_range[..num_strings].to_vec(),
            start_extents: motors.start_extents[..num_strings].to_vec(),
            home_every_episodes: motors.home_every_episodes,
            episode_count: 0,
            home_failures: vec![0; num_strings],
            out_of_use: vec![false; num_strings],
            rng,
            extras: vec![0.0_f32; num_extras],
            last_moves: vec![0_i32; num_strings],
            last_frequencies: vec![0.0_f32; num_strings],
            requested_moves: vec![0; num_strings],
            limited_moves: vec![false; num_strings],
            motor_events: Vec::new(),
            latest_reset: None,
        };
        rig.send_all_gains()?;
        rig.send_osc("/osc_from_python", vec![OscType::Bool(true)])?;
        Ok(rig)
    }

    /// Setting this flag from now on stops running moves, and `reset` and `step` then return
    /// `StopRequested`, so a stop doesn't have to wait for homing to finish.
    pub fn stop_on(&mut self, flag: Arc<AtomicBool>) {
        self.tuners.controller_mut().set_cancel_handle(flag.clone());
        self.stop = flag;
    }

    // A stopped move can look like a fault, so a stop has to be recognized before reading the result
    fn unless_stopped<T>(&self, result: Result<T>) -> Result<T> {
        if self.stop.load(Ordering::SeqCst) {
            return Err(StopRequested.into());
        }
        result
    }

    /// One action per string, plus a second one for its gain if that's being learned.
    pub fn actions_per_string(&self) -> usize {
        if self.learn_gain { 2 } else { 1 }
    }

    /// The instrument's own state beyond what's measured from the audio: where each tuner is
    /// in its travel, so the agent can see its limits coming, and the gains if they're learned.
    pub fn extras(&self) -> &[f32] {
        &self.extras
    }

    pub fn extras_len(&self) -> usize {
        self.extras.len()
    }

    /// Starts an episode. Most episodes just carry on from where the strings are. A physical
    /// reset (homing, a random start position, gains back to 1) only happens at the start
    /// and every `home_every_episodes` episodes after that. A string that can't be homed stays
    /// where it is and the others carry on. It keeps getting its moves, which can clear a jam,
    /// and homing tries again at the next physical reset. Training only stops when every
    /// string has been given up on.
    pub fn reset(&mut self) -> Result<()> {
        let physical = self.episode_count == 0
            || (self.home_every_episodes > 0 && self.episode_count % self.home_every_episodes == 0);
        self.episode_count += 1;
        self.last_moves.fill(0);
        if !physical {
            return Ok(());
        }

        let started = Instant::now();
        self.gains.fill(1.0);
        self.send_all_gains()?;

        let strings: Vec<usize> = (0..self.num_strings).filter(|string| !self.out_of_use[*string]).collect();
        let homed = self.tuners.home(&strings);
        let mut ready = Vec::with_capacity(strings.len());
        let mut jammed = Vec::new();
        let mut outcomes = vec!["out of use".to_string(); self.num_strings];
        for result in self.unless_stopped(homed)? {
            outcomes[result.string] = home_outcome_text(result.outcome).to_string();
            if result.outcome == HomeOutcome::Homed {
                self.home_failures[result.string] = 0;
                ready.push(result.string);
            } else if result.outcome == HomeOutcome::Jammed {
                jammed.push(result.string);
            } else {
                self.note_home_failure(result.string, result.outcome);
            }
        }
        if !jammed.is_empty() {
            ready.extend(self.free_jammed(&jammed, &mut outcomes)?);
        }
        ensure!(
            !self.out_of_use.iter().all(|gone| *gone),
            "every string is out of use, so there's nothing left to train. Check the motors and boards"
        );

        // Drawn for every string, so that a failure doesn't change the other strings' starts
        let mut targets = random_starts(&mut self.rng, &self.motor_range, &self.start_extents);
        targets.retain(|(string, _)| ready.contains(string));
        let results = self.tuners.move_to(&targets);
        let results = self.unless_stopped(results)?;
        self.note_events(&results);
        self.update_extras();

        let details: Vec<_> = (0..self.num_strings)
            .map(|string| if strings.contains(&string) { self.tuners.home_detail(string) } else { HomeDetail::default() })
            .collect();
        self.latest_reset = Some(ResetLogger {
            episode: 0,
            reset_secs: started.elapsed().as_secs_f32(),
            outcomes,
            expected: details.iter().map(|detail| detail.expected).collect(),
            stop_found: details.iter().map(|detail| detail.first_stall).collect(),
            check: details.iter().map(|detail| detail.check_stall).collect(),
            start_positions: self.positions(),
            motor_events: self.take_motor_events(),
        });
        Ok(())
    }

    /// Applies one step's actions and waits for the motors to finish. A positive action
    /// tightens the string. Returns the overshoot for the boundary penalty, on the same scale
    /// as the sines: a move stopped at a limit counts as a full step's worth of octaves.
    pub fn step(&mut self, action: &[f32], gates: &[f32]) -> Result<f32> {
        let per_string = self.actions_per_string();
        ensure!(
            action.len() == self.num_strings * per_string && gates.len() == action.len(),
            "expected {} actions, got {} actions and {} gates",
            self.num_strings * per_string,
            action.len(),
            gates.len()
        );

        let mut moves = Vec::with_capacity(self.num_strings);
        for string in 0..self.num_strings {
            let slot = string * per_string;
            let mut steps = 0;
            if gates[slot] != 0.0 && !self.out_of_use[string] {
                steps = self.steps_for_action(action[slot]);
            }
            self.last_moves[string] = steps;
            if steps != 0 {
                moves.push(TunerMove { string, steps: -steps });
            }

            if self.learn_gain && gates[slot + 1] != 0.0 {
                let change = 1.0 + action[slot + 1].clamp(-1.0, 1.0) * self.gain_pct_ceiling;
                self.gains[string] = (self.gains[string] * change).clamp(self.gain_min, self.gain_max);
                self.send_gain(string)?;
            }
        }

        let results = self.tuners.move_by_including_lost(&moves);
        let results = self.unless_stopped(results)?;
        self.requested_moves.copy_from_slice(&self.last_moves);
        self.limited_moves.fill(false);
        for result in &results {
            self.limited_moves[result.string] = result.limited;
        }
        self.note_events(&results);
        let num_limited = results.iter().filter(|result| result.limited).count();
        self.update_extras();
        Ok(num_limited as f32 * (1.0 + self.freq_pct_ceiling).log2())
    }

    // The size of the action spreads over the allowed sizes of move, and its sign is the direction.
    // Above an exponent of 1 the size is curved first, so more of the action range gives small moves
    fn steps_for_action(&self, action: f32) -> i32 {
        let size = action.abs().min(1.0);
        if size == 0.0 {
            return 0;
        }
        let size = size.powf(self.move_size_exponent);
        let (min, max) = (self.min_move_steps as f32, self.max_move_steps as f32);
        (action.signum() * (min + size * (max - min))).round() as i32
    }

    /// Warns when a sizeable move didn't change the pitch in the expected direction, which
    /// could mean lost steps or a tuner at its stop. Only a warning: strings also beat and
    /// pull on each other, so one reading proves nothing, but repeats on a string are worth a look.
    pub fn check_pitch_followed(&mut self, measurements: &InstrumentMeasurements) {
        for string in 0..self.num_strings {
            let (before, after) = (self.last_frequencies[string], measurements.frequencies[string]);
            let steps = self.last_moves[string];
            self.last_frequencies[string] = after;
            if steps.abs() < PITCH_CHECK_MIN_STEPS
                || before <= 0.0
                || measurements.confidences[string] < PITCH_CHECK_MIN_CONFIDENCE
            {
                continue;
            }
            let cents = 1200.0 * (after / before).log2();
            let followed = if steps > 0 { cents > PITCH_CHECK_CENTS } else { cents < -PITCH_CHECK_CENTS };
            if !followed {
                let direction = if steps > 0 { "tightened" } else { "slackened" };
                eprintln!(
                    "Warning: string {string} {direction} by {} steps, but its pitch went from {before:.1} to {after:.1} Hz",
                    steps.abs()
                );
            }
        }
    }

    /// Re-homing and failures since this was last called, for printing and logging.
    pub fn take_motor_events(&mut self) -> Vec<String> {
        std::mem::take(&mut self.motor_events)
    }

    /// The physical reset that just happened, if the latest `reset` was one.
    pub fn take_reset_report(&mut self) -> Option<ResetLogger> {
        self.latest_reset.take()
    }

    /// Full steps from the CW stop for each string, `None` if unknown.
    pub fn positions(&self) -> Vec<Option<f32>> {
        (0..self.num_strings).map(|string| self.tuners.position(string)).collect()
    }

    /// What the latest step asked of each string (positive tightens), and which moves a soft limit cut short.
    pub fn latest_moves(&self) -> (&[i32], &[bool]) {
        (&self.requested_moves, &self.limited_moves)
    }

    pub fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// Tells SuperCollider to start the strings and what gains to use. It ignores the start if
    /// they're already running, so this only does something after the patch has been restarted.
    pub fn ask_for_sound(&self) -> Result<()> {
        self.send_all_gains()?;
        self.send_osc("/osc_from_python", vec![OscType::Bool(true)])
    }

    /// Whether the pickups are silent, which would otherwise look like a very bad instrument
    /// rather than a setup problem. At startup that stops the program, and later it pauses training.
    pub fn check_for_signal(&self, measurements: &InstrumentMeasurements) -> Result<()> {
        if measurements.rms.iter().all(|rms| *rms < SILENCE_RMS) {
            bail!(
                "no signal on any string pickup. Check that SuperCollider is running, the input \
                 device and string_input_offset, and that macOS allows this app to use the microphone"
            );
        }
        Ok(())
    }

    // Reports what went wrong with a move. A string that didn't move hasn't done what the
    // action asked, so the pitch check leaves it alone.
    fn note_events(&mut self, results: &[crate::tuners::TunerResult]) {
        for result in results {
            let string = result.string;
            match result.event {
                TunerEvent::Normal => {}
                TunerEvent::Rehomed(cause) => self.motor_events.push(format!("String {string} re-homed after {cause:?}")),
                // Its pitch can't be expected to follow, and these come up every step
                TunerEvent::NotHomed | TunerEvent::MovedWhileLost(_) => self.last_moves[string] = 0,
                TunerEvent::Faulted(outcome) => {
                    self.last_moves[string] = 0;
                    self.note_home_failure(string, outcome);
                }
                TunerEvent::ReturnFailed(cause) => {
                    self.last_moves[string] = 0;
                    self.motor_events.push(format!("String {string} was re-homed but couldn't return ({cause:?}). Its position is unknown until the next physical reset"));
                }
            }
        }
    }

    // A jammed string is often only stiff, not stuck: it backs off and homes again. If it
    // jams on either, it still goes to its random start, from the steps counted since homing
    // found the stop. Returns the strings that can go to their starts.
    fn free_jammed(&mut self, jammed: &[usize], outcomes: &mut [String]) -> Result<Vec<usize>> {
        let backed_off = self.tuners.back_off_jammed(jammed);
        let backed_off = self.unless_stopped(backed_off)?;
        let (rehome, mut counted): (Vec<usize>, Vec<usize>) = jammed.iter()
            .partition(|string| backed_off.contains(&(**string, MoveOutcome::Completed)));

        let mut ready = Vec::with_capacity(jammed.len());
        if !rehome.is_empty() {
            let homed = self.tuners.home(&rehome);
            for result in self.unless_stopped(homed)? {
                let string = result.string;
                match result.outcome {
                    HomeOutcome::Homed => {
                        self.home_failures[string] = 0;
                        outcomes[string] = "homed 2nd".to_string();
                        self.motor_events.push(format!("String {string} jammed, backed off and homed on the second try"));
                        ready.push(string);
                    }
                    HomeOutcome::Jammed => counted.push(string),
                    outcome => {
                        outcomes[string] = home_outcome_text(outcome).to_string();
                        self.note_home_failure(string, outcome);
                    }
                }
            }
        }

        for string in counted {
            if self.tuners.trust_jam_guess(string) {
                outcomes[string] = "JAMMED, counted".to_string();
                self.motor_events.push(format!(
                    "String {string} jammed again, so it goes to its start from the steps counted since the stop. That position is unchecked until the next physical reset"
                ));
                ready.push(string);
            } else {
                self.note_home_failure(string, HomeOutcome::Jammed);
            }
        }
        Ok(ready)
    }

    // A false stall or a jam can clear, so those are always tried again. A StallGuard that never
    // trips would press on the stop on every try, and a lost board won't come back, so those stop.
    fn note_home_failure(&mut self, string: usize, outcome: HomeOutcome) {
        if !matches!(outcome, HomeOutcome::NeverStalled | HomeOutcome::NoResponse) {
            self.motor_events.push(format!("String {string} couldn't be homed ({outcome:?}). It keeps moving, and homing tries again at the next physical reset"));
            return;
        }
        self.home_failures[string] += 1;
        let tries = self.home_failures[string];
        if tries >= MAX_HOME_TRIES {
            self.out_of_use[string] = true;
            self.motor_events.push(format!("String {string} couldn't be homed ({outcome:?}, {tries} times in a row) and is out of use until restart. Check it by hand. Training carries on without it"));
        } else {
            self.motor_events.push(format!("String {string} couldn't be homed ({outcome:?}, try {tries} of {MAX_HOME_TRIES}). It keeps moving, and homing tries again at the next physical reset"));
        }
    }

    fn update_extras(&mut self) {
        let per_string = self.actions_per_string();
        for string in 0..self.num_strings {
            let position = self.tuners.position(string).unwrap_or(0.0);
            self.extras[string * per_string] = position / self.motor_range[string] as f32;
            if self.learn_gain {
                self.extras[string * per_string + 1] = self.gains[string];
            }
        }
    }

    fn send_all_gains(&self) -> Result<()> {
        for string in 0..self.num_strings {
            self.send_gain(string)?;
        }
        Ok(())
    }

    fn send_gain(&self, string: usize) -> Result<()> {
        self.send_osc("/string_gain", vec![OscType::Int(string as i32), OscType::Float(self.gains[string])])
    }

    fn send_osc(&self, addr: &str, args: Vec<OscType>) -> Result<()> {
        let packet = OscPacket::Message(OscMessage { addr: addr.to_string(), args });
        let bytes = encoder::encode(&packet).context("failed to encode an OSC message")?;
        // A refused send only means SuperCollider isn't up yet: check_for_signal catches
        // that if it matters, once there should be sound
        let _ = self.socket.send(&bytes);
        Ok(())
    }
}

impl Drop for StringRig {
    fn drop(&mut self) {
        self.gains.fill(1.0);
        let _ = self.send_all_gains();
        let _ = self.send_osc("/osc_from_python", vec![OscType::Bool(false)]);
    }
}

fn home_outcome_text(outcome: HomeOutcome) -> &'static str {
    match outcome {
        HomeOutcome::Homed => "homed",
        HomeOutcome::Jammed => "JAMMED",
        HomeOutcome::NeverStalled => "NO STALL",
        HomeOutcome::Unverified => "UNVERIFIED",
        HomeOutcome::NoResponse => "NO ANSWER",
    }
}

// A random start for each string, in full steps from its CW stop: `ccw` further from the stop
// than mid-travel at most, and `cw` closer to it
pub(crate) fn random_starts(rng: &mut impl Rng, motor_range: &[u32], extents: &[(u32, u32)]) -> Vec<(usize, f32)> {
    motor_range
        .iter()
        .zip(extents)
        .enumerate()
        .map(|(string, (range, (ccw, cw)))| {
            let middle = *range as f32 / 2.0;
            let offset = rng.random_range(-(*cw as f32)..=*ccw as f32);
            (string, middle + offset)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_backend::{AudioBackend, FrameRecording, strings_audio_from_recording};
    use crate::config::InstrumentKind;
    use crate::env::EnvHandler;
    use crate::logger::MainLog;
    use crate::motors::tests::pipe;
    use crate::motors::{BoardLink, MotorController};
    use crate::rollout_buffer::RolloutBuffer;
    use crate::synth::{AudioFrame, FIRST_STRING_SLOT, INSTRUMENT_SLOT, MAX_OSCILLATORS, TARGET_SLOT};
    use crate::trainer::Trainer;
    use crate::tuners::tests::{SimTuner, SimTuners, spawn_board};
    use rosc::decoder;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Duration;

    const K: usize = 2;
    const CHUNK: usize = 8192;
    const TARGET_HZ: f64 = 300.0;

    // The simulated string: pitch rises smoothly as the tuner tightens
    fn pitch_at(position: i64) -> f32 {
        110.0 * 2.0_f32.powf((4000.0 - position as f32) / 4000.0)
    }

    struct Rig {
        env: EnvHandler,
        board: SimTuners,
        audio_paused: Arc<AtomicBool>, // stops the simulated audio arriving
        osc: Arc<Mutex<Vec<(String, Vec<OscType>)>>>,
        levels: Arc<Mutex<[f32; K]>>, // how loud each simulated pickup is
        target_level: Arc<Mutex<f32>>, // the simulated live target, a sine at TARGET_HZ
        // Last, so the simulated audio and SuperCollider outlive the environment
        _stop: StopOnDrop,
    }

    struct StopOnDrop(Arc<AtomicBool>);

    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn test_config(learn_gain: bool) -> Config {
        let mut config = Config::default();
        config.random_seed = Some(214);
        config.env.instrument = InstrumentKind::Strings;
        config.env.k = K;
        config.env.learn_string_gain = learn_gain;
        config.motors.boot_timeout_secs = 1.0;
        config.motors.move_timeout_margin_secs = 0.0;
        config.motors.stop_timeout_secs = 0.05;
        config.motors.min_start_gap_secs = 0.0;
        config.motors.long_move_start_gap_secs = 0.0;
        config.motors.settle_ms = 0;
        config.motors.motor_range = vec![8500, 8500];
        config.motors.start_extents = vec![(1000, 2000), (2500, 3500)];
        config
    }

    // A whole rig with nothing real in it: simulated boards and tuners, simulated pickups whose
    // pitch and level follow the tuners and gains, and a real UDP socket standing in for SuperCollider.
    fn build_rig(mut config: Config) -> Rig {
        let osc_socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        osc_socket.set_read_timeout(Some(Duration::from_millis(5))).unwrap();
        config.motors.supercollider_address = osc_socket.local_addr().unwrap().to_string();
        let osc: Arc<Mutex<Vec<(String, Vec<OscType>)>>> = Arc::new(Mutex::new(Vec::new()));
        let gains = Arc::new(Mutex::new([1.0_f32; K]));
        let stop = Arc::new(AtomicBool::new(false));

        let (log, gains_for_osc, stop_osc) = (osc.clone(), gains.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut buffer = [0_u8; 1024];
            while !stop_osc.load(Ordering::SeqCst) {
                let Ok(count) = osc_socket.recv(&mut buffer) else { continue };
                let (_, packet) = decoder::decode_udp(&buffer[..count]).unwrap();
                if let OscPacket::Message(message) = packet {
                    if message.addr == "/string_gain" {
                        if let [OscType::Int(string), OscType::Float(gain)] = message.args[..] {
                            gains_for_osc.lock().unwrap()[string as usize] = gain;
                        }
                    }
                    log.lock().unwrap().push((message.addr, message.args));
                }
            }
        });

        // String 0 is board 1's motor 1 and string 1 is board 2's motor 1
        let board: SimTuners = Arc::new(Mutex::new(HashMap::new()));
        board.lock().unwrap().insert(1, SimTuner { true_position: 3000, ..Default::default() });
        let board_2: SimTuners = Arc::new(Mutex::new(HashMap::new()));
        board_2.lock().unwrap().insert(1, SimTuner { true_position: 5000, ..Default::default() });
        let mut links = Vec::new();
        for (id, shared) in [(1_u8, board.clone()), (2, board_2.clone())] {
            let (to_board, from_host) = pipe();
            let (to_host, from_board) = pipe();
            spawn_board(id, shared, from_host, to_host);
            links.push(BoardLink {
                port_name: format!("sim{id}"),
                reader: Box::new(from_board),
                writer: Box::new(to_board),
            });
        }
        let controller = MotorController::from_links(links, &config.motors, K).unwrap();
        let rig = StringRig::new(controller, &config).unwrap();

        let (recording, mut recorder) = FrameRecording::new(CHUNK, K, 0);
        let levels = gains.clone();
        let (tuners_1, tuners_2, stop_audio) = (board.clone(), board_2, stop.clone());
        let audio_paused = Arc::new(AtomicBool::new(false));
        let paused = audio_paused.clone();
        let target_level = Arc::new(Mutex::new(0.3_f32));
        let target_level_for_audio = target_level.clone();
        std::thread::spawn(move || {
            let mut phases = [0.0_f64; K];
            let mut target_phase = 0.0_f64;
            while !stop_audio.load(Ordering::SeqCst) {
                if paused.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                let positions = [
                    tuners_1.lock().unwrap()[&1].true_position,
                    tuners_2.lock().unwrap()[&1].true_position,
                ];
                let levels = *gains.lock().unwrap();
                let target = *target_level_for_audio.lock().unwrap();
                for _ in 0..512 {
                    let mut frame: AudioFrame = [0.0; FIRST_STRING_SLOT + MAX_OSCILLATORS];
                    // Only read with a live target, as the input stream only fills it then
                    target_phase += TARGET_HZ / 48000.0;
                    frame[TARGET_SLOT] = target * (target_phase * std::f64::consts::TAU).sin() as f32;
                    for string in 0..K {
                        phases[string] += pitch_at(positions[string]) as f64 / 48000.0;
                        let sample = 0.5 * levels[string] * (phases[string] * std::f64::consts::TAU).sin() as f32;
                        frame[FIRST_STRING_SLOT + string] = sample;
                        frame[INSTRUMENT_SLOT] += sample;
                    }
                    let _ = recorder.push(frame);
                }
                std::thread::sleep(Duration::from_micros(500));
            }
        });

        let audio = AudioBackend::Strings(strings_audio_from_recording(&config, recording));
        let env = EnvHandler::from_parts(&config, audio, Some(rig)).unwrap();
        Rig { env, board, audio_paused, osc, levels, target_level, _stop: StopOnDrop(stop) }
    }

    fn moves_made(rig: &Rig) -> Vec<(bool, i64, bool)> {
        rig.board.lock().unwrap()[&1].moves.clone()
    }

    fn sent(rig: &Rig, addr: &str) -> Vec<Vec<OscType>> {
        std::thread::sleep(Duration::from_millis(30));
        rig.osc.lock().unwrap().iter().filter(|(a, _)| a == addr).map(|(_, args)| args.clone()).collect()
    }

    #[test]
    fn starts_the_feedback_and_stops_it_at_the_end() {
        let rig = build_rig(test_config(true));
        assert_eq!(sent(&rig, "/osc_from_python"), vec![vec![OscType::Bool(true)]]);
        let Rig { env, osc, _stop, .. } = rig;
        drop(env);
        std::thread::sleep(Duration::from_millis(30));
        let seen = osc.lock().unwrap().clone();
        assert_eq!(seen.last().unwrap(), &("/osc_from_python".to_string(), vec![OscType::Bool(false)]));
        // Any learned gains are back at 1 before the feedback stops
        let gains: Vec<_> = seen.iter().rev().skip(1).take(K).collect();
        assert!(gains.iter().all(|(addr, args)| addr == "/string_gain" && args[1] == OscType::Float(1.0)));
    }

    #[test]
    fn nothing_but_the_motor_is_learned_by_default() {
        let mut rig = build_rig(test_config(false));
        assert_eq!(rig.env.get_action_len(), K);
        rig.env.reset().unwrap();
        // Only the initial gains of 1, sent at startup and at the physical reset
        let gains = sent(&rig, "/string_gain");
        rig.env.step(&vec![0.5; K], &vec![1.0; K]).unwrap();
        assert_eq!(sent(&rig, "/string_gain"), gains);
    }

    #[test]
    fn observation_reports_measured_pitch_level_and_travel() {
        let mut rig = build_rig(test_config(false));
        let obs = rig.env.reset().unwrap().clone();
        let filterbank = rig.env.get_log_filter_bank_len() * 2;
        assert_eq!(obs.len(), filterbank + K * 2 + K);

        let position = rig.board.lock().unwrap()[&1].true_position;
        let measured = rig.env.get_instrument_measurements();
        let cents = 1200.0 * (measured.frequencies[0] / pitch_at(position)).log2();
        assert!(cents.abs() < 3.0, "pitch is {cents} cents off");
        // A sine of amplitude 0.5
        assert!((measured.rms[0] - 0.5 / std::f32::consts::SQRT_2).abs() < 0.02);
        assert!(measured.confidences[0] > 0.9);
        // Position as a share of the travel, after the measured slots
        let share = obs[filterbank + K * 2];
        assert!((share - position as f32 / 8500.0).abs() < 1e-3, "{share}");
    }

    #[test]
    fn a_positive_action_tightens_and_gates_hold() {
        let mut rig = build_rig(test_config(false));
        rig.env.reset().unwrap();
        let before = rig.board.lock().unwrap()[&1].true_position;
        let count = moves_made(&rig).len();

        // Half an action on an open gate: squared, a quarter of the way from 20 to 200 steps, tighter
        rig.env.step(&vec![0.5, 0.5], &vec![1.0, 0.0]).unwrap();
        assert_eq!(rig.board.lock().unwrap()[&1].true_position, before - 65);
        assert_eq!(moves_made(&rig).len(), count + 1);

        // A closed gate holds, whatever the action says
        rig.env.step(&vec![1.0, 1.0], &vec![0.0, 0.0]).unwrap();
        assert_eq!(moves_made(&rig).len(), count + 1);

        // Negative slackens
        rig.env.step(&vec![-1.0, 0.0], &vec![1.0, 0.0]).unwrap();
        assert_eq!(rig.board.lock().unwrap()[&1].true_position, before + 135);
    }

    #[test]
    fn a_physical_reset_reports_what_homing_found_and_others_report_nothing() {
        let mut config = test_config(false);
        config.motors.home_every_episodes = 2;
        let mut rig = build_rig(config);
        rig.env.reset().unwrap();
        let report = rig.env.take_reset_report(7).expect("the first reset is physical");
        assert_eq!(report.episode, 7);
        assert_eq!(report.outcomes, vec!["homed", "homed"]);
        assert_eq!(report.expected, vec![None, None], "nothing was known yet");
        assert!(report.stop_found[0].unwrap() >= 3000.0, "{report:?}");
        assert!(report.check[0].is_some() && report.start_positions[1].unwrap() > 400.0, "{report:?}");
        assert!(rig.env.take_reset_report(7).is_none(), "it's only reported once");

        rig.env.reset().unwrap();
        assert!(rig.env.take_reset_report(8).is_none(), "the next episode carries on without moving");

        // A failure shows up in the report, for the string it happened to
        rig.board.lock().unwrap().get_mut(&1).unwrap().false_stalls = vec![500];
        rig.env.reset().unwrap();
        let report = rig.env.take_reset_report(9).unwrap();
        assert_eq!(report.outcomes[0], "UNVERIFIED");
        assert_eq!(report.outcomes[1], "homed");
        assert!(report.expected[1].is_some(), "{report:?}");
        assert_eq!(report.start_positions[0], None);
        assert!(report.motor_events.iter().any(|event| event.contains("String 0 couldn't be homed")), "{report:?}");
    }

    // String 0 starts 3000 steps from its stop. The simulated false stalls make it stiff: the
    // first one stands in for the stop, then each one stops the next move after that many steps.
    fn reset_with_stalls(stalls: Vec<i64>) -> (Rig, ResetLogger) {
        let mut rig = build_rig(test_config(false));
        rig.board.lock().unwrap().get_mut(&1).unwrap().false_stalls = stalls;
        rig.env.reset().unwrap();
        let report = rig.env.take_reset_report(0).unwrap();
        (rig, report)
    }

    fn assert_at_its_start(rig: &Rig, report: &ResetLogger) {
        let position = report.start_positions[0].expect("it has a position");
        assert_eq!(position as i64, rig.board.lock().unwrap()[&1].true_position, "{report:?}");
        // Mid-travel 4250, then 2000 tighter to 1000 slacker
        assert!((2250.0..=5250.0).contains(&position), "{report:?}");
    }

    #[test]
    fn a_jammed_string_that_backs_off_freely_is_homed_again() {
        // Leaving the stop stalls twice, 550 steps out: jammed. Backing off then runs freely.
        let (rig, report) = reset_with_stalls(vec![3050, 300, 250]);
        assert_eq!(report.outcomes, vec!["homed 2nd", "homed"]);
        let moves = moves_made(&rig);
        assert!(moves.contains(&(false, 2000, true)), "backed off 2000 steps with StallGuard on: {moves:?}");
        assert_at_its_start(&rig, &report);
        assert!(report.motor_events.iter().any(|event| event.contains("homed on the second try")), "{report:?}");
    }

    #[test]
    fn a_string_that_jams_while_backing_off_goes_to_its_start_by_counting() {
        let (rig, report) = reset_with_stalls(vec![3050, 300, 250, 1000]);
        assert_eq!(report.outcomes[0], "JAMMED, counted");
        // Counted from the stop: 300 + 250 + 1000, which is where the simulated string really is
        assert_at_its_start(&rig, &report);
        assert!(report.motor_events.iter().any(|event| event.contains("String 0 jammed again")), "{report:?}");
    }

    #[test]
    fn a_string_that_jams_on_its_second_homing_goes_to_its_start_by_counting() {
        // Backs off freely, then the second homing finds the stop and jams leaving it again
        let (rig, report) = reset_with_stalls(vec![3050, 300, 250, 2600, 300, 250]);
        assert_eq!(report.outcomes[0], "JAMMED, counted");
        assert_at_its_start(&rig, &report);
    }

    #[test]
    fn a_step_report_shows_the_move_the_position_and_harmonic_jumps() {
        let mut rig = build_rig(test_config(false));
        rig.env.reset().unwrap();
        let before = rig.env.string_rig().unwrap().positions();
        // A full action tightens string 0, and string 1 stays put
        rig.env.step(&vec![1.0, 0.0], &vec![1.0, 0.0]).unwrap();
        let report = rig.env.step_report(3, -0.5, 1.25).unwrap();
        assert_eq!((report.episode, report.step, report.total_steps), (3, 1, 1));
        assert_eq!(report.moves, vec![200, 0]);
        assert_eq!(report.limited, vec![false, false]);
        assert_eq!(report.positions[0], before[0].map(|p| p - 200.0));
        assert_eq!(report.pitch_jumped, vec![false, false], "{report:?}");
        assert!((report.loss - (report.wasserstein + report.level + report.mssl)).abs() < 1e-5);
        assert!(report.frequencies[0] > 0.0);

        // A string that moves by itself is marked: here the simulated string is retuned behind its back
        rig.board.lock().unwrap().get_mut(&1).unwrap().true_position -= 4000;
        std::thread::sleep(Duration::from_millis(30));
        rig.env.step(&vec![0.0, 0.0], &vec![0.0, 0.0]).unwrap();
        let report = rig.env.step_report(3, -0.5, 1.0).unwrap();
        assert_eq!(report.moves, vec![0, 0]);
        assert!(report.pitch_jumped[0], "{report:?}");
    }

    #[test]
    fn a_target_put_back_from_a_checkpoint_is_the_one_that_sounds() {
        let mut rig = build_rig(test_config(false));
        rig.env.target.set(&[220.0, 660.0], &[0.5, 0.25]).unwrap();
        assert_eq!(rig.env.target.get_frequencies(), [220.0, 660.0]);
        assert_eq!(rig.env.target.get_amplitudes(), [0.5, 0.25]);
        rig.env.reset().unwrap();
        let (frequencies, _) = rig.env.measure_target();
        let mut heard = frequencies.to_vec();
        heard.sort_by(f32::total_cmp);
        assert!((heard[0] - 220.0).abs() < 2.0 && (heard[1] - 660.0).abs() < 2.0, "{heard:?}");
        assert!(rig.env.target.set(&[220.0], &[0.5]).is_err(), "a target with too few partials is refused");
    }

    #[test]
    fn the_target_stays_in_the_range_the_strings_can_reach() {
        let rig = build_rig(test_config(false));
        let target = rig.env.target.get_frequencies();
        println!("target on the strings: {target:?} amps {:?}", rig.env.target.get_amplitudes());
        assert!(target.iter().all(|f| (40.0..=1000.0).contains(f)), "{target:?}");
    }

    fn live_config() -> Config {
        let mut config = test_config(false);
        config.env.target_source = crate::config::TargetSource::Live;
        config
    }

    #[test]
    fn a_live_target_is_the_recorded_one_and_has_no_known_partials() {
        let mut rig = build_rig(live_config());
        assert!(rig.env.known_target().is_none());
        rig.env.reset().unwrap();
        let (frequencies, _) = rig.env.measure_target();
        assert!(frequencies.iter().any(|hz| (hz - TARGET_HZ as f32).abs() < 3.0), "{frequencies:?}");

        rig.env.step(&vec![0.5, 0.0], &vec![1.0, 0.0]).unwrap();
        let report = rig.env.step_report(0, -0.5, 1.0).unwrap();
        // A sine of amplitude 0.3 is at 20 log10(0.3 / sqrt 2) = -13.5 dB
        let target_db = report.target_db.unwrap();
        assert!((target_db + 13.5).abs() < 0.5, "{target_db}");
        assert!((report.target_peaks[0] - TARGET_HZ as f32).abs() < 3.0, "{report:?}");
    }

    #[test]
    fn a_drawn_target_ignores_the_target_channel() {
        let mut rig = build_rig(test_config(false));
        assert!(rig.env.known_target().is_some());
        rig.env.target.set(&[220.0, 660.0], &[0.5, 0.25]).unwrap();
        rig.env.reset().unwrap();
        let (frequencies, _) = rig.env.measure_target();
        assert!(frequencies.iter().all(|hz| (hz - TARGET_HZ as f32).abs() > 10.0), "{frequencies:?}");
        rig.env.step(&vec![0.0, 0.0], &vec![0.0, 0.0]).unwrap();
        let report = rig.env.step_report(0, -0.5, 1.0).unwrap();
        assert!(report.target_db.is_none() && report.target_peaks.is_empty());
    }

    #[test]
    fn a_silent_live_target_holds_training_until_it_returns() {
        let mut rig = build_rig(live_config());
        rig.env.reset().unwrap();
        *rig.target_level.lock().unwrap() = 0.0;
        let target_level = rig.target_level.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(800));
            *target_level.lock().unwrap() = 0.3;
        });
        let moves_before = moves_made(&rig).len();
        let started = std::time::Instant::now();
        rig.env.step(&vec![0.5, 0.0], &vec![1.0, 0.0]).unwrap();
        assert!(started.elapsed() >= Duration::from_millis(800), "{:?}", started.elapsed());
        assert_eq!(moves_made(&rig).len(), moves_before + 1, "only the step's own move, nothing while waiting");
        let report = rig.env.step_report(0, -0.5, 1.0).unwrap();
        assert!(report.target_db.unwrap() > -20.0, "the step's result comes from after the silence: {report:?}");
    }

    #[test]
    fn startup_fails_when_no_live_target_arrives() {
        let mut config = live_config();
        config.motors.signal_wait_secs = 0.3;
        let mut rig = build_rig(config);
        *rig.target_level.lock().unwrap() = 0.0;
        std::thread::sleep(Duration::from_millis(30));
        let error = rig.env.wait_for_strings().unwrap_err();
        assert!(error.to_string().contains("no target audio"), "{error}");
        assert!(moves_made(&rig).is_empty());
    }

    #[test]
    fn actions_spread_over_the_allowed_sizes_of_move() {
        let rig = build_rig(test_config(false));
        let strings = rig.env.string_rig().unwrap();
        assert_eq!(strings.steps_for_action(0.0), 0);
        assert_eq!(strings.steps_for_action(0.0001), 20);
        assert_eq!(strings.steps_for_action(-0.0001), -20);
        // Squared by default: half an action is a quarter of the way from 20 to 200
        assert_eq!(strings.steps_for_action(0.5), 65);
        assert_eq!(strings.steps_for_action(-0.5), -65);
        assert_eq!(strings.steps_for_action(1.0), 200);
        assert_eq!(strings.steps_for_action(-3.0), -200);
    }

    #[test]
    fn an_exponent_of_1_spreads_moves_evenly() {
        let mut config = test_config(false);
        config.motors.move_size_exponent = 1.0;
        let rig = build_rig(config);
        let strings = rig.env.string_rig().unwrap();
        assert_eq!(strings.steps_for_action(0.0001), 20);
        assert_eq!(strings.steps_for_action(0.5), 110);
        assert_eq!(strings.steps_for_action(-1.0), -200);
    }

    #[test]
    fn pitch_in_the_observation_follows_the_motors() {
        let mut config = test_config(false);
        // On a busy machine the simulated pickups can still deliver audio from before the move
        config.motors.settle_ms = 50;
        let mut rig = build_rig(config);
        rig.env.reset().unwrap();
        let before = rig.env.get_instrument_measurements().frequencies[0];
        rig.env.step(&vec![1.0, 0.0], &vec![1.0, 0.0]).unwrap();
        let after = rig.env.get_instrument_measurements().frequencies[0];
        let expected = 1200.0 * 200.0 / 4000.0;
        let cents = 1200.0 * (after / before).log2();
        assert!((cents - expected).abs() < 5.0, "moved {cents} cents, expected {expected}");
    }

    #[test]
    fn hits_the_limit_and_reports_it_as_overshoot() {
        let mut rig = build_rig(test_config(false));
        rig.env.reset().unwrap();
        rig.board.lock().unwrap().get_mut(&1).unwrap().moves.clear();
        let mut overshoot = 0.0;
        // Tighten until the 200-step margin stops it
        for _ in 0..30 {
            overshoot = rig.env.step(&vec![1.0, 0.0], &vec![1.0, 0.0]).unwrap().2;
        }
        assert!(overshoot > 0.0);
        assert_eq!(rig.board.lock().unwrap()[&1].true_position, 200);
    }

    #[test]
    fn physically_resets_every_fourth_episode_only() {
        let mut config = test_config(false);
        config.motors.home_every_episodes = 4;
        let mut rig = build_rig(config);
        let homing_runs = |rig: &Rig| moves_made(rig).iter().filter(|(is_cw, steps, _)| *is_cw && *steps > 700).count();

        rig.env.reset().unwrap();
        let after_first = homing_runs(&rig);
        assert_eq!(after_first, 1, "homes at the very start");
        let position = rig.board.lock().unwrap()[&1].true_position;

        for episode in 1..4 {
            rig.env.reset().unwrap();
            assert_eq!(homing_runs(&rig), after_first, "episode {episode} stays put");
            assert_eq!(rig.board.lock().unwrap()[&1].true_position, position, "episode {episode} stays put");
        }
        rig.env.reset().unwrap();
        assert_eq!(homing_runs(&rig), after_first + 1, "homes on the fourth episode after that");
    }

    #[test]
    fn start_positions_stay_in_the_old_windows() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..200 {
            let starts = random_starts(&mut rng, &[8500, 9000], &[(1000, 2000), (2500, 3500)]);
            assert!((2250.0..=5250.0).contains(&starts[0].1), "{:?}", starts[0]);
            assert!((1000.0..=7000.0).contains(&starts[1].1), "{:?}", starts[1]);
        }
    }

    #[test]
    fn gain_is_optional_and_learned_within_its_limits() {
        let mut config = test_config(true);
        config.motors.string_gain_min = 0.5;
        let mut rig = build_rig(config);
        assert_eq!(rig.env.get_action_len(), K * 2);
        let obs = rig.env.reset().unwrap().clone();
        let filterbank = rig.env.get_log_filter_bank_len() * 2;
        assert_eq!(obs.len(), filterbank + K * 2 + K * 2);

        // [string 0 motor, string 0 gain, string 1 motor, string 1 gain]
        let level_before = rig.env.get_instrument_measurements().rms[0];
        let actions = vec![0.0, -1.0, 0.0, 0.0];
        let gates = vec![0.0, 1.0, 0.0, 0.0];
        let mut obs = Vec::new();
        for _ in 0..40 {
            obs = rig.env.step(&actions, &gates).unwrap().0.clone();
        }
        // Down 5% per step until it reaches the minimum, and the other string doesn't change
        assert!((obs[filterbank + K * 2 + 1] - 0.5).abs() < 1e-6);
        assert!((obs[filterbank + K * 2 + 3] - 1.0).abs() < 1e-6);
        std::thread::sleep(Duration::from_millis(30));
        rig.env.step(&actions, &gates).unwrap();
        let level_after = rig.env.get_instrument_measurements().rms[0];
        assert!((level_after / level_before - 0.5).abs() < 0.05, "{level_before} to {level_after}");

        let gains = sent(&rig, "/string_gain");
        assert!(gains.iter().all(|args| matches!(args[..], [OscType::Int(_), OscType::Float(g)] if (0.5..=1.0).contains(&g))));
    }

    #[test]
    fn a_physical_reset_puts_learned_gains_back_to_one() {
        let mut config = test_config(true);
        config.motors.home_every_episodes = 1;
        let mut rig = build_rig(config);
        rig.env.reset().unwrap();
        rig.env.step(&vec![0.0, -1.0, 0.0, 0.0], &vec![0.0, 1.0, 0.0, 0.0]).unwrap();
        let obs = rig.env.reset().unwrap().clone();
        let gain_slot = rig.env.get_log_filter_bank_len() * 2 + K * 2 + 1;
        assert_eq!(obs[gain_slot], 1.0);
    }

    #[test]
    fn a_jammed_tuner_keeps_getting_moves_and_recovers_at_the_next_homing() {
        let mut config = test_config(false);
        config.motors.home_every_episodes = 2;
        let mut rig = build_rig(config);
        rig.env.reset().unwrap();
        rig.board.lock().unwrap().get_mut(&1).unwrap().jammed = true;
        rig.board.lock().unwrap().get_mut(&1).unwrap().false_stalls = vec![10];
        // A stall on a CW move sends it back to the stop, where it can't get away again
        rig.env.step(&vec![0.5, 0.0], &vec![1.0, 0.0]).unwrap();
        let strings = rig.env.string_rig().unwrap();
        assert!(!strings.out_of_use[0], "a jam can clear, so it isn't given up on");
        assert_eq!(strings.tuners.position(0), None);

        // The agent's moves still reach it, and don't make training stop
        let moves_so_far = moves_made(&rig).len();
        rig.env.step(&vec![0.5, 0.5], &vec![1.0, 1.0]).unwrap();
        assert_eq!(moves_made(&rig).len(), moves_so_far + 1);
        assert_eq!(rig.env.string_rig().unwrap().last_moves[0], 0, "the pitch check leaves it alone");

        // An episode in between doesn't home it, as usual
        rig.board.lock().unwrap().get_mut(&1).unwrap().jammed = false;
        rig.env.reset().unwrap();
        assert_eq!(rig.env.string_rig().unwrap().tuners.position(0), None);

        // The next physical reset does, and it's back
        rig.env.reset().unwrap();
        assert!(rig.env.string_rig().unwrap().tuners.position(0).is_some());
    }

    #[test]
    fn a_string_that_fails_to_home_keeps_moving_and_the_others_get_their_start() {
        let mut config = test_config(false);
        config.motors.home_every_episodes = 1;
        let mut rig = build_rig(config);
        rig.board.lock().unwrap().get_mut(&1).unwrap().false_stalls = vec![500];
        rig.env.reset().unwrap();
        let strings = rig.env.string_rig().unwrap();
        assert_eq!(strings.tuners.position(0), None);
        assert!(!strings.out_of_use[0], "this kind of failure is always tried again");
        let start = strings.tuners.position(1).unwrap();
        assert!(start > 400.0, "string 1 went on to its random start, got {start}");

        // Its actions still move it, and that isn't reported as a tuning problem
        let moves_so_far = moves_made(&rig).len();
        rig.env.step(&vec![0.5, 0.5], &vec![1.0, 1.0]).unwrap();
        assert_eq!(moves_made(&rig).len(), moves_so_far + 1);
        assert_eq!(rig.env.string_rig().unwrap().last_moves[0], 0);

        // Once homing works it's back in use
        rig.env.reset().unwrap();
        let strings = rig.env.string_rig().unwrap();
        assert!(strings.tuners.position(0).is_some());
        assert_eq!(strings.home_failures[0], 0);
    }

    #[test]
    fn a_string_that_never_stalls_is_given_up_on_but_a_false_stall_is_not() {
        let mut config = test_config(false);
        config.motors.home_every_episodes = 1;
        let mut rig = build_rig(config);
        rig.board.lock().unwrap().get_mut(&1).unwrap().stall_lag = 300;
        for _ in 0..MAX_HOME_TRIES + 1 {
            rig.env.reset().unwrap();
        }
        assert!(!rig.env.string_rig().unwrap().out_of_use[0]);

        rig.board.lock().unwrap().get_mut(&1).unwrap().stall_lag = 0;
        rig.board.lock().unwrap().get_mut(&1).unwrap().stallguard_broken = true;
        for _ in 0..MAX_HOME_TRIES {
            rig.env.reset().unwrap();
        }
        assert!(rig.env.string_rig().unwrap().out_of_use[0]);

        // It gets nothing more, neither homing nor the agent's moves
        let moves_so_far = moves_made(&rig).len();
        rig.env.reset().unwrap();
        rig.env.step(&vec![0.5, 0.5], &vec![1.0, 1.0]).unwrap();
        assert_eq!(moves_made(&rig).len(), moves_so_far);
    }

    #[test]
    fn training_only_stops_when_every_string_is_out_of_use() {
        let mut rig = build_rig(test_config(false));
        rig.env.string_rig_mut().unwrap().out_of_use.fill(true);
        let error = rig.env.reset().map(|_| ()).unwrap_err();
        assert!(error.to_string().contains("nothing left to train"), "{error}");
    }

    #[test]
    fn silence_holds_training_and_asks_for_the_strings_again() {
        let mut rig = build_rig(test_config(false));
        rig.env.reset().unwrap();
        silence(&rig);
        let asked_before = sent(&rig, "/osc_from_python").len();
        // The simulated patch comes back when it's sent the gains, which is what a restart needs
        rig.env.step(&vec![0.5, 0.0], &vec![1.0, 0.0]).unwrap();
        assert!(rig.env.get_instrument_measurements().rms[0] > SILENCE_RMS, "the step's result comes from after the silence");
        std::thread::sleep(Duration::from_millis(30));
        assert!(sent(&rig, "/osc_from_python").len() > asked_before);
    }

    #[test]
    fn missing_audio_holds_the_motors_and_the_step_until_it_returns() {
        let mut rig = build_rig(test_config(false));
        rig.env.reset().unwrap();
        rig.audio_paused.store(true, Ordering::SeqCst);
        let paused = rig.audio_paused.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(2500));
            paused.store(false, Ordering::SeqCst);
        });
        let moves_before = moves_made(&rig).len();
        let started = std::time::Instant::now();
        rig.env.step(&vec![0.5, 0.0], &vec![1.0, 0.0]).unwrap();
        assert!(started.elapsed() >= Duration::from_millis(2500), "{:?}", started.elapsed());
        assert_eq!(moves_made(&rig).len(), moves_before + 1, "only the step's own move, nothing while waiting");
        assert!(rig.env.get_instrument_measurements().rms[0] > SILENCE_RMS);
    }

    #[test]
    fn a_stop_ends_the_wait_for_sound() {
        let mut rig = build_rig(test_config(false));
        let flag = Arc::new(AtomicBool::new(false));
        rig.env.stop_on(flag.clone());
        rig.env.reset().unwrap();
        rig.audio_paused.store(true, Ordering::SeqCst);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            flag.store(true, Ordering::SeqCst);
        });
        let started = std::time::Instant::now();
        let _ = rig.env.step(&vec![0.5, 0.0], &vec![1.0, 0.0]);
        assert!(started.elapsed() < Duration::from_secs(4), "{:?}", started.elapsed());
    }

    #[test]
    fn silent_pickups_are_recognized_with_a_clear_message() {
        let mut rig = build_rig(test_config(false));
        rig.env.reset().unwrap();
        let measurements = InstrumentMeasurements::new(K);
        let strings = rig.env.string_rig().unwrap();
        let error = strings.check_for_signal(&measurements).unwrap_err();
        assert!(error.to_string().contains("no signal"));
    }

    // Waits for the startup gains to arrive, so they can't undo the silence afterwards
    fn silence(rig: &Rig) {
        std::thread::sleep(Duration::from_millis(30));
        *rig.levels.lock().unwrap() = [0.0; K];
    }

    #[test]
    fn startup_fails_on_silence_before_any_motor_moves() {
        let mut config = test_config(false);
        config.motors.signal_wait_secs = 0.3;
        let mut rig = build_rig(config);
        silence(&rig);
        let error = rig.env.wait_for_strings().unwrap_err();
        assert!(error.to_string().contains("no signal"), "{error}");
        assert!(moves_made(&rig).is_empty());
    }

    #[test]
    fn startup_gives_the_strings_time_to_start_sounding() {
        let mut config = test_config(false);
        config.motors.signal_wait_secs = 10.0;
        let mut rig = build_rig(config);
        silence(&rig);
        let levels = rig.levels.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            *levels.lock().unwrap() = [0.5; K];
        });
        rig.env.wait_for_strings().unwrap();
    }

    #[test]
    fn a_stop_during_a_physical_reset_is_not_reported_as_a_fault() {
        let mut rig = build_rig(test_config(false));
        let flag = Arc::new(AtomicBool::new(true));
        rig.env.stop_on(flag);
        let error = rig.env.reset().map(|_| ()).unwrap_err();
        assert!(error.is::<StopRequested>(), "{error}");
        assert!(moves_made(&rig).is_empty(), "nothing starts once a stop is requested");
    }

    #[test]
    fn a_stop_during_a_step_is_not_reported_as_a_fault() {
        let mut rig = build_rig(test_config(false));
        let flag = Arc::new(AtomicBool::new(false));
        rig.env.stop_on(flag.clone());
        rig.env.reset().unwrap();
        // Would otherwise be a fault, as in the jammed-tuner test above
        rig.board.lock().unwrap().get_mut(&1).unwrap().jammed = true;
        rig.board.lock().unwrap().get_mut(&1).unwrap().false_stalls = vec![10];
        flag.store(true, Ordering::SeqCst);
        let error = rig.env.step(&vec![0.5, 0.0], &vec![1.0, 0.0]).map(|_| ()).unwrap_err();
        assert!(error.is::<StopRequested>(), "{error}");
    }

    #[test]
    fn a_stop_interrupts_homing_that_is_already_running() {
        let mut config = test_config(false);
        // Slow enough that the first move is still running when the stop comes
        config.motors.min_start_gap_secs = 0.2;
        let mut rig = build_rig(config);
        let flag = Arc::new(AtomicBool::new(false));
        rig.env.stop_on(flag.clone());
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            flag.store(true, Ordering::SeqCst);
        });
        let error = rig.env.reset().map(|_| ()).unwrap_err();
        assert!(error.is::<StopRequested>(), "{error}");
    }

    #[test]
    fn sines_can_leave_amplitude_alone() {
        let mut config = Config::default();
        config.random_seed = Some(214);
        config.headless = true;
        config.env.k = K;
        config.env.learn_amplitude = false;
        let mut env = EnvHandler::new(&config).unwrap();
        assert_eq!(env.get_action_len(), K);
        env.reset().unwrap();
        let (frequency, amplitudes) = (env.instrument.get_frequencies()[0], env.instrument.get_amplitudes().to_vec());
        env.step(&vec![1.0, 0.0], &vec![1.0, 0.0]).unwrap();
        assert!((env.instrument.get_frequencies()[0] / frequency - 1.05).abs() < 1e-4);
        assert_eq!(env.instrument.get_amplitudes(), &amplitudes[..]);

        // With it on, as before: two actions per oscillator, amplitude in the odd slots
        config.env.learn_amplitude = true;
        let mut env = EnvHandler::new(&config).unwrap();
        assert_eq!(env.get_action_len(), K * 2);
        env.reset().unwrap();
        let amplitude = env.instrument.get_amplitudes()[0];
        env.step(&vec![0.0, 1.0, 0.0, 0.0], &vec![0.0, 1.0, 0.0, 0.0]).unwrap();
        assert!((env.instrument.get_amplitudes()[0] / amplitude - 1.05).abs() < 1e-4 || env.instrument.get_amplitudes()[0] == 1.0);
    }

    // The real training path: rollouts and a PPO update, on the simulated instrument
    #[test]
    fn a_training_update_runs_on_the_strings() {
        for learn_gain in [false, true] {
            let mut config = test_config(learn_gain);
            config.ppo.rollout_steps = 16;
            config.ppo.minibatch = 8;
            config.ppo.num_epochs = 1;
            config.env.episode_horizon = 8;
            let directory = std::env::temp_dir().join(format!("dal2_strings_test_{}_{learn_gain}", std::process::id()));
            config.log_path = directory.to_string_lossy().to_string();
            std::fs::create_dir_all(&directory).unwrap();

            let mut rig = build_rig(config.clone());
            let num_actions = rig.env.get_action_len();
            let num_obs = rig.env.get_obs_len();
            let mut logger = MainLog::new(&config).unwrap();
            let mut trainer = Trainer::new(
                config.clone(),
                num_obs,
                num_actions,
                config.ppo.actor_learning_rate,
                config.ppo.critic_learning_rate,
                config.device,
            ).unwrap();
            let mut buffer = RolloutBuffer::new(
                config.ppo.rollout_steps,
                num_actions,
                num_obs,
                config.ppo.gamma,
                config.ppo.gae_lambda,
                Arc::new(AtomicBool::new(false)),
                trainer.get_device(),
            );
            trainer.collect_rollouts(&mut buffer, &mut rig.env, config.ppo.rollout_steps, &mut logger).unwrap();
            let log = std::fs::read_to_string(logger.log_path()).unwrap();
            assert_eq!(log.lines().filter(|line| line.contains("\"type\":\"Step\"")).count(), config.ppo.rollout_steps, "every step is logged");
            let stats = trainer.update_step(0, &buffer, &config).unwrap();
            assert!(stats.policy_loss.is_finite() && stats.value_loss.is_finite());
            let _ = std::fs::remove_dir_all(&directory);
        }
    }
}
