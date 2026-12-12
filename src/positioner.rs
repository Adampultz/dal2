use crate::config::Config;
use crate::motors::{Direction, MICROSTEPS_PER_FULL_STEP, MotorController, MoveOutcome, MoveRunner};
use crate::strings::random_starts;
use crate::tuners::{HomeOutcome, ManualMove, TunerEvent, Tuners};
use anyhow::Result;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::fmt::Write;
use std::time::Duration;

pub const HELP: &str = "\
Motors are numbered from 0. Board 1 runs 0, 2, 4, 6 and board 2 runs 1, 3, 5, 7.
<motors> is one motor number or 'all'; leaving it out means all.

  <motors> cw <steps>        Tighten. StallGuard is always on
  <motors> ccw <steps>       Slacken. StallGuard is off unless the position is unknown
                             or near the stop
     Add 'force' to ignore the soft limits, 'sg' or 'nosg' to choose StallGuard on ccw
  <motors> limits            Run to the CW stop and stay there, to tighten strings at the far end
  <motors> home              Find the CW stop, check it, and back off
  <motors> center            Go to mid-travel (needs a known position)
  <motors> test              Move out and back, and check the boards report it correctly
  <motors> release           Home, then turn CCW far past the soft limits, to take the strings
                             off. A motor that can't be homed doesn't turn
  random                     Home all, then go to random start positions, as training does.
                             A motor that can't be homed is left where it is
  <motors> stop              Stop one motor or all of them
  speed <steps per second>   Set the speed of all motors
  status                     Show positions and limits
  listen <seconds>           Show everything the boards say
  help                       Show this
  quit                       Stop the motors and leave

You can give a motor a command while others are moving, and each command reports back when
it ends. A motor has to finish, or be stopped, before it takes another command, and starts
on a board are spaced out across all commands. 'speed' and 'listen' wait for all motors.
Ctrl-C stops all motors, and if nothing is moving it leaves the program.";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    One(usize),
    All,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Command {
    Move { target: Target, direction: Direction, steps: u32, force: bool, stallguard_ccw: Option<bool> },
    Limits(Target),
    Home(Target),
    Center(Target),
    Test(Target),
    Release(Target),
    Random,
    Stop(Target),
    Speed(u32),
    Status,
    Listen(f32),
    Help,
    Quit,
}

/// Reads one typed line. An empty line gives `Ok(None)`.
pub fn parse_command(line: &str) -> Result<Option<Command>, String> {
    let lowered = line.trim().to_lowercase();
    let words: Vec<&str> = lowered.split_whitespace().collect();
    if words.is_empty() {
        return Ok(None);
    }
    let (target, rest) = match words[0].parse::<usize>() {
        Ok(motor) => (Some(Target::One(motor)), &words[1..]),
        Err(_) if words[0] == "all" => (Some(Target::All), &words[1..]),
        Err(_) => (None, &words[..]),
    };
    let Some(verb) = rest.first() else {
        return Err("what should it do? Type 'help' for the commands".to_string());
    };
    let args = &rest[1..];
    let number = |what: &str| -> Result<f32, String> {
        args.first()
            .ok_or_else(|| format!("{verb} needs {what}"))?
            .parse::<f32>()
            .map_err(|_| format!("{verb} needs {what}, as a number"))
    };
    let whole = |what: &str| -> Result<u32, String> {
        args.first()
            .ok_or_else(|| format!("{verb} needs {what}"))?
            .parse::<u32>()
            .map_err(|_| format!("{verb} needs {what}, as a whole number"))
    };
    let chosen = target.unwrap_or(Target::All);
    let no_target = |command: Command| -> Result<Option<Command>, String> {
        if target.is_some() {
            Err(format!("{verb} applies to all motors, so leave out the motor"))
        } else {
            Ok(Some(command))
        }
    };

    match *verb {
        "cw" | "ccw" => {
            let steps = whole("a number of steps")?;
            if steps == 0 {
                return Err("the number of steps must be above 0".to_string());
            }
            let (mut force, mut stallguard_ccw) = (false, None);
            for option in &args[1..] {
                match *option {
                    "force" => force = true,
                    "sg" => stallguard_ccw = Some(true),
                    "nosg" => stallguard_ccw = Some(false),
                    other => return Err(format!("unknown option '{other}'")),
                }
            }
            if *verb == "cw" && stallguard_ccw == Some(false) {
                return Err("CW moves always keep StallGuard on, because they run towards the stop".to_string());
            }
            let direction = if *verb == "cw" { Direction::Cw } else { Direction::Ccw };
            Ok(Some(Command::Move { target: chosen, direction, steps, force, stallguard_ccw }))
        }
        "limits" => Ok(Some(Command::Limits(chosen))),
        "home" => Ok(Some(Command::Home(chosen))),
        "center" | "centre" => Ok(Some(Command::Center(chosen))),
        "test" => Ok(Some(Command::Test(chosen))),
        "release" => Ok(Some(Command::Release(chosen))),
        "random" => no_target(Command::Random),
        "stop" => Ok(Some(Command::Stop(chosen))),
        "speed" => {
            let speed = whole("a speed")?;
            if speed == 0 {
                return Err("the speed must be above 0".to_string());
            }
            no_target(Command::Speed(speed))
        }
        "status" => no_target(Command::Status),
        "listen" => {
            let seconds = number("a number of seconds")?;
            if !(seconds > 0.0 && seconds <= 600.0) {
                return Err("listen for between 0 and 600 seconds".to_string());
            }
            no_target(Command::Listen(seconds))
        }
        "help" => Ok(Some(Command::Help)),
        "quit" | "exit" => Ok(Some(Command::Quit)),
        other => Err(format!("unknown command '{other}'. Type 'help' for the commands")),
    }
}

/// Runs the commands, and turns the results into text to show.
pub struct Positioner<M: MoveRunner = MotorController> {
    tuners: Tuners<M>,
    start_extents: Vec<(u32, u32)>,
    home_escape_steps: f32,
    release_steps: u32,
    rng: StdRng,
}

impl<M: MoveRunner> Positioner<M> {
    pub fn new(tuners: Tuners<M>, config: &Config) -> Self {
        let rng = match config.random_seed {
            Some(seed) => StdRng::seed_from_u64(seed + 3),
            None => rand::make_rng(),
        };
        let num_strings = tuners.num_strings();
        Self {
            tuners,
            start_extents: config.motors.start_extents.iter().copied().take(num_strings).collect(),
            home_escape_steps: config.motors.home_escape_steps as f32,
            release_steps: config.motors.release_steps,
            rng,
        }
    }

    pub fn tuners_mut(&mut self) -> &mut Tuners<M> {
        &mut self.tuners
    }

    /// A copy of this positioner for running one command separately, through `controller`.
    pub fn fork(&mut self, controller: M) -> Self {
        Self {
            tuners: self.tuners.fork(controller),
            start_extents: self.start_extents.clone(),
            home_escape_steps: self.home_escape_steps,
            release_steps: self.release_steps,
            rng: StdRng::seed_from_u64(self.rng.random()),
        }
    }

    /// Takes over what a fork learned about these motors.
    pub fn absorb(&mut self, fork: &Self, motors: &[usize]) {
        self.tuners.absorb(&fork.tuners, motors);
    }

    /// Which motors a command is going to move, or why it can't. Commands that don't move
    /// anything have none.
    pub fn motors_moved_by(&self, command: Command) -> Result<Vec<usize>, String> {
        match command {
            Command::Move { target, .. }
            | Command::Limits(target)
            | Command::Home(target)
            | Command::Center(target)
            | Command::Test(target)
            | Command::Release(target) => self.motors(target),
            Command::Random => Ok((0..self.tuners.num_strings()).collect()),
            _ => Ok(Vec::new()),
        }
    }

    pub fn motors(&self, target: Target) -> Result<Vec<usize>, String> {
        match target {
            Target::All => Ok((0..self.tuners.num_strings()).collect()),
            Target::One(motor) if motor < self.tuners.num_strings() => Ok(vec![motor]),
            Target::One(motor) => Err(format!(
                "there's no motor {motor}: this session has motors 0 to {}. Use --motors to change that",
                self.tuners.num_strings() - 1
            )),
        }
    }

    /// Returns what to show. An `Err` means the boards can't be relied on any more.
    pub fn run(&mut self, command: Command) -> Result<String> {
        match self.run_inner(command)? {
            Ok(text) => Ok(text),
            Err(message) => Ok(message),
        }
    }

    fn run_inner(&mut self, command: Command) -> Result<Result<String, String>> {
        let mut text = String::new();
        match command {
            Command::Move { target, direction, steps, force, stallguard_ccw } => {
                let motors = match self.motors(target) {
                    Ok(motors) => motors,
                    Err(message) => return Ok(Err(message)),
                };
                let moves: Vec<ManualMove> = motors.iter().map(|string| {
                    let near_stop = self.tuners.position(*string).is_none_or(|p| p < self.home_escape_steps);
                    ManualMove {
                        string: *string,
                        direction,
                        full_steps: steps,
                        force,
                        stallguard_ccw: stallguard_ccw.unwrap_or(near_stop),
                    }
                }).collect();
                for result in self.tuners.move_manually(&moves)? {
                    let _ = write!(text, "Motor {}: {}", result.string, outcome_text(result.outcome));
                    if let Some(moved) = result.moved {
                        let _ = write!(text, ", moved {moved:.0} steps");
                    }
                    let _ = write!(text, ", {}", position_text(result.position));
                    if result.limited {
                        text.push_str(" (stopped at a soft limit; add 'force' to go past it)");
                    }
                    text.push('\n');
                }
            }
            Command::Limits(target) => {
                let motors = match self.motors(target) {
                    Ok(motors) => motors,
                    Err(message) => return Ok(Err(message)),
                };
                for result in self.tuners.run_to_stop(&motors)? {
                    let line = match result.outcome {
                        HomeOutcome::Homed => "at the CW stop. Run 'home' afterwards to confirm the position".to_string(),
                        other => format!("didn't reach the stop: {}", home_text(other)),
                    };
                    let _ = writeln!(text, "Motor {}: {line}", result.string);
                }
            }
            Command::Home(target) => {
                let motors = match self.motors(target) {
                    Ok(motors) => motors,
                    Err(message) => return Ok(Err(message)),
                };
                for result in self.tuners.home(&motors)? {
                    let _ = writeln!(
                        text,
                        "Motor {}: {}, {}",
                        result.string,
                        home_text(result.outcome),
                        position_text(self.tuners.position(result.string))
                    );
                }
            }
            Command::Center(target) => {
                let motors = match self.motors(target) {
                    Ok(motors) => motors,
                    Err(message) => return Ok(Err(message)),
                };
                let mut known = Vec::new();
                for motor in motors {
                    if self.tuners.position(motor).is_some() {
                        known.push((motor, self.tuners.travel(motor).1));
                    } else {
                        let _ = writeln!(text, "Motor {motor}: position unknown, so run 'home' first");
                    }
                }
                for result in self.tuners.move_to(&known)? {
                    let _ = writeln!(text, "Motor {}: {}", result.string, position_text(result.position));
                }
            }
            Command::Test(target) => {
                let motors = match self.motors(target) {
                    Ok(motors) => motors,
                    Err(message) => return Ok(Err(message)),
                };
                // One at a time, so a problem can be pinned on one motor
                for motor in motors {
                    let _ = writeln!(text, "Motor {motor}: {}", self.test_motor(motor)?);
                }
            }
            Command::Release(target) => {
                let motors = match self.motors(target) {
                    Ok(motors) => motors,
                    Err(message) => return Ok(Err(message)),
                };
                // Counted from home, so a motor that can't be homed has nothing to count from
                let mut homed = Vec::with_capacity(motors.len());
                for result in self.tuners.home(&motors)? {
                    if result.outcome == HomeOutcome::Homed {
                        homed.push(result.string);
                    } else {
                        let _ = writeln!(text, "Motor {}: {}. Not released", result.string, home_text(result.outcome));
                    }
                }
                // Past the soft limits, so forced. StallGuard off: there's no stop that way, and
                // a false trip would leave the string half wound off
                let moves: Vec<ManualMove> = homed.iter().map(|string| ManualMove {
                    string: *string,
                    direction: Direction::Ccw,
                    full_steps: self.release_steps,
                    force: true,
                    stallguard_ccw: false,
                }).collect();
                for result in self.tuners.move_manually(&moves)? {
                    let _ = write!(text, "Motor {}: ", result.string);
                    if result.outcome == MoveOutcome::Completed {
                        text.push_str("released");
                    } else {
                        text.push_str(outcome_text(result.outcome));
                    }
                    if let Some(moved) = result.moved {
                        let _ = write!(text, ", moved {moved:.0} steps");
                    }
                    let _ = writeln!(text, ", {}", position_text(result.position));
                }
            }
            Command::Random => {
                let motors: Vec<usize> = (0..self.tuners.num_strings()).collect();
                let results = self.tuners.home(&motors)?;
                // A motor that can't be homed stays where it is, and the others carry on
                let mut homed = Vec::with_capacity(results.len());
                for result in results {
                    if result.outcome == HomeOutcome::Homed {
                        homed.push(result.string);
                    } else {
                        let _ = writeln!(text, "Motor {}: {}. Leaving it where it is", result.string, home_text(result.outcome));
                    }
                }
                let ranges = self.tuners.motor_range().to_vec();
                let mut targets = random_starts(&mut self.rng, &ranges, &self.start_extents);
                targets.retain(|(motor, _)| homed.contains(motor));
                for result in self.tuners.move_to(&targets)? {
                    let _ = write!(text, "Motor {}: {}", result.string, position_text(result.position));
                    match result.event {
                        TunerEvent::Normal => {}
                        TunerEvent::Rehomed(_) => text.push_str(" (re-homed on the way, after a stall)"),
                        other => {
                            let _ = write!(text, " PROBLEM: {other:?}");
                        }
                    }
                    text.push('\n');
                }
            }
            Command::Stop(_) => {
                self.tuners.controller_mut().stop_all();
                text.push_str("Told all motors to stop\n");
            }
            Command::Speed(speed) => {
                self.tuners.controller_mut().set_speed(speed)?;
                let _ = writeln!(text, "Speed set to {speed} full steps per second");
                if speed < 50 {
                    text.push_str("Warning: at very low speeds StallGuard reads near zero, so expect false stalls\n");
                }
            }
            Command::Status => {
                for motor in 0..self.tuners.num_strings() {
                    let (lowest, middle, highest) = self.tuners.travel(motor);
                    let fault = if self.tuners.is_faulted(motor) { " OUT OF USE until homed" } else { "" };
                    let _ = writeln!(
                        text,
                        "Motor {motor}: {}, soft limits {lowest:.0} to {highest:.0}, mid-travel {middle:.0}{fault}",
                        position_text(self.tuners.position(motor))
                    );
                }
            }
            Command::Listen(seconds) => {
                let lines = self.tuners.controller_mut().listen(Duration::from_secs_f32(seconds))?;
                if lines.is_empty() {
                    text.push_str("Nothing heard\n");
                }
                for line in lines {
                    let _ = writeln!(text, "{line}");
                }
            }
            Command::Help => {
                text.push_str(HELP);
                text.push('\n');
            }
            Command::Quit => {
                self.tuners.controller_mut().stop_all();
                text.push_str("Stopped\n");
            }
        }
        Ok(Ok(text))
    }

    // Away from the stop and back, checking that each move reports exactly what was asked for
    fn test_motor(&mut self, motor: usize) -> Result<String> {
        const TEST_STEPS: u32 = 100;
        let expected = TEST_STEPS as f32;
        let leg = |direction, stallguard_ccw| ManualMove {
            string: motor,
            direction,
            full_steps: TEST_STEPS,
            force: true,
            stallguard_ccw,
        };
        let out = self.tuners.move_manually(&[leg(Direction::Ccw, false)])?[0];
        if out.outcome != MoveOutcome::Completed || out.moved != Some(expected) {
            return Ok(format!("FAIL going out: {}, moved {:?} steps", outcome_text(out.outcome), out.moved));
        }
        let back = self.tuners.move_manually(&[leg(Direction::Cw, false)])?[0];
        if back.outcome != MoveOutcome::Completed || back.moved != Some(-expected) {
            return Ok(format!("FAIL coming back: {}, moved {:?} steps", outcome_text(back.outcome), back.moved));
        }
        Ok(format!(
            "PASS: {TEST_STEPS} steps out and back, {} microsteps each way",
            TEST_STEPS as i64 * MICROSTEPS_PER_FULL_STEP
        ))
    }
}

fn outcome_text(outcome: MoveOutcome) -> &'static str {
    match outcome {
        MoveOutcome::Completed => "done",
        MoveOutcome::Stalled => "STALLED",
        MoveOutcome::TimedOut => "stopped before finishing",
        MoveOutcome::Unconfirmed => "NO ANSWER from the board",
        MoveOutcome::Refused => "REFUSED: the board has no working driver for it",
        MoveOutcome::NotStarted => "not moved",
    }
}

fn home_text(outcome: HomeOutcome) -> &'static str {
    match outcome {
        HomeOutcome::Homed => "homed",
        HomeOutcome::Jammed => "JAMMED at the stop: check the tuner by hand",
        HomeOutcome::NeverStalled => "NEVER STALLED, so StallGuard can't be relied on",
        HomeOutcome::Unverified => "UNVERIFIED: it never stalled twice in the same place",
        HomeOutcome::NoResponse => "NO ANSWER, refused or interrupted",
    }
}

fn position_text(position: Option<f32>) -> String {
    match position {
        Some(position) => format!("position {position:.0}"),
        None => "position unknown".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motors::tests::pipe;
    use crate::motors::{BoardLink, MotorController};
    use crate::tuners::tests::{SimTuner, SimTuners, spawn_board};
    use std::collections::HashMap;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    fn parse(line: &str) -> Command {
        parse_command(line).unwrap().unwrap()
    }

    #[test]
    fn parses_what_the_help_says() {
        assert_eq!(parse_command("   "), Ok(None));
        assert_eq!(parse("0 cw 100"), Command::Move { target: Target::One(0), direction: Direction::Cw, steps: 100, force: false, stallguard_ccw: None });
        assert_eq!(parse("ALL CCW 500 force nosg"), Command::Move { target: Target::All, direction: Direction::Ccw, steps: 500, force: true, stallguard_ccw: Some(false) });
        assert_eq!(parse("cw 50"), Command::Move { target: Target::All, direction: Direction::Cw, steps: 50, force: false, stallguard_ccw: None });
        assert_eq!(parse("7 ccw 1 sg"), Command::Move { target: Target::One(7), direction: Direction::Ccw, steps: 1, force: false, stallguard_ccw: Some(true) });
        assert_eq!(parse("3 home"), Command::Home(Target::One(3)));
        assert_eq!(parse("home"), Command::Home(Target::All));
        assert_eq!(parse("limits"), Command::Limits(Target::All));
        assert_eq!(parse("2 limits"), Command::Limits(Target::One(2)));
        assert_eq!(parse("centre"), Command::Center(Target::All));
        assert_eq!(parse("4 test"), Command::Test(Target::One(4)));
        assert_eq!(parse("random"), Command::Random);
        assert_eq!(parse("release"), Command::Release(Target::All));
        assert_eq!(parse("6 release"), Command::Release(Target::One(6)));
        assert_eq!(parse("stop"), Command::Stop(Target::All));
        assert_eq!(parse("1 stop"), Command::Stop(Target::One(1)));
        assert_eq!(parse("speed 150"), Command::Speed(150));
        assert_eq!(parse("listen 2.5"), Command::Listen(2.5));
        assert_eq!(parse("exit"), Command::Quit);
    }

    #[test]
    fn refuses_what_it_should() {
        for line in ["0", "fly", "0 cw", "0 cw many", "0 cw -5", "0 cw 0", "0 cw 5 maybe", "0 cw 5 nosg", "speed", "speed 0", "3 speed 100", "3 random", "listen 0", "listen 9999"] {
            assert!(parse_command(line).is_err(), "{line}");
        }
    }

    struct Rig {
        positioner: Positioner,
        board: SimTuners,
    }

    fn rig(start: i64) -> Rig {
        let mut config = Config::default();
        config.random_seed = Some(214);
        config.motors.boot_timeout_secs = 1.0;
        config.motors.move_timeout_margin_secs = 0.0;
        config.motors.stop_timeout_secs = 0.05;
        config.motors.min_start_gap_secs = 0.0;
        config.motors.long_move_start_gap_secs = 0.0;
        config.motors.motor_range = vec![8500, 8500];
        config.motors.start_extents = vec![(1000, 2000), (2500, 3500)];
        let board: SimTuners = Arc::new(Mutex::new(HashMap::new()));
        board.lock().unwrap().insert(1, SimTuner { true_position: start, ..Default::default() });
        let board_2: SimTuners = Arc::new(Mutex::new(HashMap::new()));
        board_2.lock().unwrap().insert(1, SimTuner { true_position: start, ..Default::default() });
        let mut links = Vec::new();
        for (id, shared) in [(1_u8, board.clone()), (2, board_2)] {
            let (to_board, from_host) = pipe();
            let (to_host, from_board) = pipe();
            spawn_board(id, shared, from_host, to_host);
            links.push(BoardLink { port_name: format!("sim{id}"), reader: Box::new(from_board), writer: Box::new(to_board) });
        }
        let controller = MotorController::from_links(links, &config.motors, 2).unwrap();
        let tuners = Tuners::new(controller, &config.motors, 2).unwrap();
        Rig { positioner: Positioner::new(tuners, &config), board }
    }

    impl Rig {
        fn say(&mut self, line: &str) -> String {
            self.positioner.run(parse(line)).unwrap()
        }

        fn true_position(&self) -> i64 {
            self.board.lock().unwrap()[&1].true_position
        }
    }

    #[test]
    fn moves_work_before_anything_is_homed() {
        let mut rig = rig(3000);
        let text = rig.say("0 ccw 200");
        assert!(text.contains("Motor 0: done, moved 200 steps, position unknown"), "{text}");
        assert_eq!(rig.true_position(), 3200);
        let text = rig.say("0 cw 700");
        assert!(text.contains("moved -700 steps"), "{text}");
        assert_eq!(rig.true_position(), 2500);
    }

    #[test]
    fn limits_runs_to_the_stop_and_stays_there() {
        let mut rig = rig(3000);
        let text = rig.say("0 limits");
        assert!(text.contains("Motor 0: at the CW stop"), "{text}");
        assert_eq!(rig.true_position(), 0);
        assert!(rig.say("status").contains("Motor 0: position 0"));
        // Moving out from there goes exactly as far as asked, with StallGuard on to catch a jam
        rig.say("0 ccw 50");
        let last = *rig.board.lock().unwrap()[&1].moves.last().unwrap();
        assert_eq!(last, (false, 50, true));
        assert_eq!(rig.true_position(), 50);
    }

    #[test]
    fn home_and_center_track_the_position() {
        let mut rig = rig(3000);
        assert!(rig.say("0 center").contains("position unknown, so run 'home' first"));
        assert!(rig.say("0 home").contains("Motor 0: homed, position 400"));
        assert_eq!(rig.true_position(), 400);
        assert!(rig.say("0 center").contains("Motor 0: position 4250"));
        assert_eq!(rig.true_position(), 4250);
    }

    #[test]
    fn soft_limits_apply_unless_forced() {
        let mut rig = rig(1000);
        rig.say("0 home");
        let text = rig.say("0 cw 1000");
        assert!(text.contains("moved -200 steps, position 200"), "{text}");
        assert!(text.contains("soft limit"), "{text}");
        assert_eq!(rig.true_position(), 200);
        // At the limit, an unforced move goes nowhere
        let count = rig.board.lock().unwrap()[&1].moves.len();
        assert!(rig.say("0 cw 100").contains("not moved"));
        assert_eq!(rig.board.lock().unwrap()[&1].moves.len(), count);
        // Forced, it goes
        rig.say("0 cw 100 force");
        assert_eq!(rig.true_position(), 100);
        // Now inside the margin: it can always come back out
        rig.say("0 ccw 300");
        assert_eq!(rig.true_position(), 400);
    }

    #[test]
    fn a_stall_leaves_the_position_unknown_without_rehoming() {
        let mut rig = rig(1000);
        rig.say("0 home");
        rig.board.lock().unwrap().get_mut(&1).unwrap().false_stalls = vec![50];
        let before = rig.board.lock().unwrap()[&1].moves.len();
        let text = rig.say("0 ccw 100 sg");
        assert!(text.contains("STALLED"), "{text}");
        assert!(text.contains("position unknown"), "{text}");
        assert_eq!(rig.board.lock().unwrap()[&1].moves.len(), before + 1, "no automatic homing");
    }

    #[test]
    fn stallguard_on_slackening_follows_the_position_and_can_be_chosen() {
        let mut rig = rig(3000);
        let last_sg = |rig: &Rig| rig.board.lock().unwrap()[&1].moves.last().unwrap().2;
        rig.say("0 ccw 10");
        assert!(last_sg(&rig), "position unknown");
        rig.say("0 home");
        rig.say("0 ccw 10");
        assert!(!last_sg(&rig), "homing has just shown it can leave the stop");
        rig.say("0 cw 100");
        rig.say("0 ccw 10");
        assert!(last_sg(&rig), "closer to the stop than the home position");
        rig.say("0 ccw 500");
        rig.say("0 ccw 10");
        assert!(!last_sg(&rig), "well away from the stop");
        rig.say("0 ccw 10 sg");
        assert!(last_sg(&rig), "asked for");
        rig.say("0 home");
        rig.say("0 ccw 10 nosg");
        assert!(!last_sg(&rig), "asked for");
    }

    #[test]
    fn all_means_every_motor_in_the_session() {
        let mut rig = rig(3000);
        let text = rig.say("all ccw 10");
        assert!(text.contains("Motor 0: done") && text.contains("Motor 1: done"), "{text}");
        let text = rig.say("home");
        assert!(text.contains("Motor 0: homed") && text.contains("Motor 1: homed"), "{text}");
        assert!(rig.say("5 ccw 10").contains("there's no motor 5"));
    }

    #[test]
    fn random_homes_first_then_stays_in_the_start_windows() {
        let mut rig = rig(3000);
        let text = rig.say("random");
        assert!(text.contains("Motor 0: position"), "{text}");
        assert!((2250..=5250).contains(&rig.true_position()), "{}", rig.true_position());
    }

    #[test]
    fn random_carries_on_without_a_motor_that_will_not_home() {
        let mut rig = rig(3000);
        rig.board.lock().unwrap().get_mut(&1).unwrap().stallguard_broken = true;
        let text = rig.say("random");
        assert!(text.contains("Motor 0: ") && text.contains("Leaving it where it is"), "{text}");
        assert!(text.contains("Motor 1: position"), "{text}");
        assert!(!text.contains("Motor 0: position"), "{text}");
    }

    #[test]
    fn release_homes_then_turns_far_past_the_soft_limit() {
        let mut rig = rig(3000);
        let text = rig.say("release");
        assert!(text.contains("Motor 0: released, moved 45000 steps, position 45400"), "{text}");
        assert!(text.contains("Motor 1: released"), "{text}");
        // From the home position, 400 steps off the stop, with StallGuard off
        assert_eq!(rig.true_position(), 400 + 45000);
        assert_eq!(*rig.board.lock().unwrap()[&1].moves.last().unwrap(), (false, 45000, false));
    }

    #[test]
    fn homing_after_a_release_comes_all_the_way_back() {
        let mut rig = rig(3000);
        rig.say("0 release");
        let text = rig.say("0 home");
        assert!(text.contains("Motor 0: homed, position 400"), "{text}");
        assert_eq!(rig.true_position(), 400);
        // It searched from where it was, plus the usual margin: escape 400 and twice the tolerance 150
        let reach = rig.board.lock().unwrap()[&1].moves.iter().find(|(is_cw, steps, _)| *is_cw && *steps > 40000).unwrap().1;
        assert_eq!(reach, 45400 + 400 + 300);
    }

    #[test]
    fn a_release_stopped_part_way_still_homes() {
        let mut rig = rig(3000);
        rig.say("0 home");
        // As if stopped part way: forced out past the travel
        rig.say("0 ccw 20000 force nosg");
        assert!(rig.say("0 home").contains("Motor 0: homed, position 400"));
        assert_eq!(rig.true_position(), 400);
    }

    #[test]
    fn release_leaves_a_motor_that_will_not_home() {
        let mut rig = rig(3000);
        rig.board.lock().unwrap().get_mut(&1).unwrap().stallguard_broken = true;
        let text = rig.say("release");
        assert!(text.contains("Motor 0: NEVER STALLED") && text.contains("Not released"), "{text}");
        assert!(text.contains("Motor 1: released"), "{text}");
        assert!(rig.true_position() < 9000, "{}", rig.true_position());
    }

    #[test]
    fn test_command_reports_pass_and_fail() {
        let mut rig = rig(3000);
        assert!(rig.say("0 test").contains("PASS"));
        assert_eq!(rig.true_position(), 3000, "ends where it started");
        rig.board.lock().unwrap().get_mut(&1).unwrap().false_cw_stalls = vec![30];
        let text = rig.say("0 test");
        assert!(text.contains("FAIL coming back: STALLED"), "{text}");
    }

    #[test]
    fn status_shows_faults_until_homing_succeeds() {
        let mut rig = rig(0);
        rig.board.lock().unwrap().get_mut(&1).unwrap().jammed = true;
        assert!(rig.say("0 home").contains("JAMMED"));
        assert!(rig.say("status").contains("Motor 0: position unknown") && rig.say("status").contains("OUT OF USE"));
        rig.board.lock().unwrap().get_mut(&1).unwrap().jammed = false;
        rig.say("0 home");
        assert!(!rig.say("status").contains("OUT OF USE"));
    }

    #[test]
    fn cancelling_interrupts_a_home_and_the_position_stays_unknown() {
        let mut rig = rig(3000);
        let cancel = rig.positioner.tuners_mut().controller_mut().cancel_handle();
        cancel.store(true, Ordering::SeqCst);
        let text = rig.say("0 home");
        assert!(text.contains("NO ANSWER, refused or interrupted"), "{text}");
        cancel.store(false, Ordering::SeqCst);
        assert!(rig.say("0 home").contains("homed, position 400"));
    }

    #[test]
    fn stopping_one_motor_during_a_home_leaves_the_other_to_finish() {
        let mut rig = rig(3000);
        let stops = rig.positioner.tuners_mut().controller_mut().motor_stop_handle();
        stops[1].store(true, Ordering::SeqCst);
        let text = rig.say("home");
        assert!(text.contains("Motor 0: homed"), "{text}");
        assert!(text.contains("Motor 1: NO ANSWER, refused or interrupted"), "{text}");
        assert!(rig.say("status").contains("Motor 1: position unknown"));

        // The program carries on, and motor 1 can be homed once the stop is over
        stops[1].store(false, Ordering::SeqCst);
        assert!(rig.say("1 home").contains("Motor 1: homed"));
    }

    #[test]
    fn speed_and_stop_reach_the_motors() {
        let mut rig = rig(3000);
        assert!(rig.say("speed 100").contains("100"));
        assert!(rig.say("speed 10").contains("Warning"));
        assert!(rig.say("stop").contains("stop"));
    }
}
