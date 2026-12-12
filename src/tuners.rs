use crate::config::MotorConfig;
use crate::motors::{Direction, MICROSTEPS_PER_FULL_STEP, MotorController, MotorMove, MoveOutcome, MoveResult, MoveRunner};
use anyhow::{Result, ensure};
use std::collections::HashMap;

/// How homing ended for one string.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HomeOutcome {
    Homed,
    /// Reached the stop but couldn't leave it. Check the tuner by hand.
    Jammed,
    /// Went further than the stop can be and never stalled, so StallGuard can't be relied on
    NeverStalled,
    /// Stalled, but never twice in the same place
    Unverified,
    /// The board refused the move or didn't answer
    NoResponse,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HomeResult {
    pub string: usize,
    pub outcome: HomeOutcome,
}

/// What the latest homing of a string found, in full steps.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HomeDetail {
    /// Where the string was believed to be beforehand
    pub expected: Option<f32>,
    /// How far it ran before the first stall
    pub first_stall: Option<f32>,
    /// How far the check run from the backed-off position went before stalling
    pub check_stall: Option<f32>,
}

/// One requested move in full steps. Positive slackens the string (away from the CW stop),
/// negative tightens it.
#[derive(Debug, Clone, Copy)]
pub struct TunerMove {
    pub string: usize,
    pub steps: i32,
}

/// What happened to a string during a move, apart from it simply moving.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TunerEvent {
    Normal,
    /// Not moved, because its position isn't known
    NotHomed,
    /// A stall or an unanswered move made the position untrustworthy, so the string was
    /// re-homed and returned to where it was
    Rehomed(MoveOutcome),
    /// The string couldn't be homed. It won't move again until `home` succeeds.
    Faulted(HomeOutcome),
    /// Re-homed successfully, but the move back then failed. The position is unknown.
    ReturnFailed(MoveOutcome),
    /// Its position is unknown, but it was moved anyway, which can clear a jam. This is how it ended.
    MovedWhileLost(MoveOutcome),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TunerResult {
    pub string: usize,
    /// Full steps from the CW stop after the move, or `None` if unknown
    pub position: Option<f32>,
    /// The move was shortened or skipped to stay inside the soft limits
    pub limited: bool,
    pub event: TunerEvent,
}

/// One directly commanded move, outside training. `force` ignores the soft limits, which don't apply
/// anyway while the position is unknown. CW moves always keep StallGuard on.
#[derive(Debug, Clone, Copy)]
pub struct ManualMove {
    pub string: usize,
    pub direction: Direction,
    pub full_steps: u32,
    pub force: bool,
    pub stallguard_ccw: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManualResult {
    pub string: usize,
    pub outcome: MoveOutcome,
    /// Signed full steps moved, positive = away from the stop. `None` if unknown.
    pub moved: Option<f32>,
    pub position: Option<f32>,
    pub limited: bool,
}

/// Keeps track of where each tuner is, in steps from its CW stop, on top of `MotorController`.
/// Positions come from the step counts the boards report. The only physical reference is the
/// CW stop, so whenever a position can't be trusted the string is homed against it again.
pub struct Tuners<M: MoveRunner = MotorController> {
    controller: M,
    positions: Vec<Option<i64>>, // microsteps from the CW stop; None = unknown
    last_known: Vec<Option<i64>>,
    faulted: Vec<bool>,
    home_details: Vec<HomeDetail>,
    lost_travel: Vec<i64>, // microsteps moved away from the stop since the position was lost
    lost_travel_limit: i64,
    motor_range: Vec<u32>,
    cw_safety_margin: u32,
    ccw_safety_margin: u32,
    escape_steps: u32,
    tolerance_steps: u32,
    stallguard_off_steps: u32,
    // After homing jammed: microsteps from the stop it found, counted since then
    jam_guesses: Vec<Option<i64>>,
    // The position is such a count, never checked against the stop
    guessed: Vec<bool>,
    jam_back_off_steps: u32,
}

/// Where a string is in its one homing sequence. `moved` is how far it has got from the stop,
/// in microsteps, and `retried` says it has already stalled once while leaving it.
#[derive(Debug, Clone, Copy)]
enum HomeLeg {
    ToStop,
    Away { moved: i64, retried: bool },
    Check { moved_away: i64 },
    Leave { outcome: HomeOutcome, moved: i64, retried: bool },
}

impl<M: MoveRunner> Tuners<M> {
    /// All positions start unknown, so nothing can move until `home` has run.
    pub fn new(controller: M, config: &MotorConfig, num_strings: usize) -> Result<Self> {
        ensure!(
            config.motor_range.len() >= num_strings,
            "motor_range has {} entries for {num_strings} strings",
            config.motor_range.len()
        );
        ensure!(
            config.home_escape_steps > config.home_tolerance_steps,
            "home_escape_steps must be larger than home_tolerance_steps"
        );
        ensure!(
            config.home_escape_steps >= config.cw_safety_margin,
            "home_escape_steps must not be inside cw_safety_margin"
        );
        for (string, range) in config.motor_range.iter().take(num_strings).enumerate() {
            ensure!(
                *range > config.home_escape_steps + config.ccw_safety_margin,
                "motor_range of string {string} is too small for the escape distance and margins"
            );
        }
        Ok(Self {
            controller,
            positions: vec![None; num_strings],
            last_known: vec![None; num_strings],
            faulted: vec![false; num_strings],
            home_details: vec![HomeDetail::default(); num_strings],
            lost_travel: vec![0; num_strings],
            lost_travel_limit: config.lost_travel_steps as i64 * MICROSTEPS_PER_FULL_STEP,
            motor_range: config.motor_range[..num_strings].to_vec(),
            cw_safety_margin: config.cw_safety_margin,
            ccw_safety_margin: config.ccw_safety_margin,
            escape_steps: config.home_escape_steps,
            tolerance_steps: config.home_tolerance_steps,
            stallguard_off_steps: stallguard_off_steps(config.speed, config.acceleration),
            jam_guesses: vec![None; num_strings],
            guessed: vec![false; num_strings],
            jam_back_off_steps: config.jam_back_off_steps,
        })
    }

    /// A copy of what's known about the strings, working through `controller`, for a command
    /// that runs separately. `absorb` brings back what it found out.
    pub fn fork(&self, controller: M) -> Self {
        Self {
            controller,
            positions: self.positions.clone(),
            last_known: self.last_known.clone(),
            faulted: self.faulted.clone(),
            home_details: self.home_details.clone(),
            lost_travel: self.lost_travel.clone(),
            lost_travel_limit: self.lost_travel_limit,
            motor_range: self.motor_range.clone(),
            cw_safety_margin: self.cw_safety_margin,
            ccw_safety_margin: self.ccw_safety_margin,
            escape_steps: self.escape_steps,
            tolerance_steps: self.tolerance_steps,
            stallguard_off_steps: self.stallguard_off_steps,
            jam_guesses: self.jam_guesses.clone(),
            guessed: self.guessed.clone(),
            jam_back_off_steps: self.jam_back_off_steps,
        }
    }

    /// Takes over what a fork learned about these strings, leaving the rest alone.
    pub fn absorb(&mut self, fork: &Self, strings: &[usize]) {
        for string in strings {
            self.positions[*string] = fork.positions[*string];
            self.last_known[*string] = fork.last_known[*string];
            self.faulted[*string] = fork.faulted[*string];
            self.home_details[*string] = fork.home_details[*string];
            self.lost_travel[*string] = fork.lost_travel[*string];
            self.jam_guesses[*string] = fork.jam_guesses[*string];
            self.guessed[*string] = fork.guessed[*string];
        }
    }

    /// Full steps from the CW stop, or `None` if unknown.
    pub fn position(&self, string: usize) -> Option<f32> {
        self.positions[string].map(|p| p as f32 / MICROSTEPS_PER_FULL_STEP as f32)
    }

    /// Finds the CW stop of each string and leaves it `home_escape_steps` away. A stall alone
    /// could be a false trip, so the position only counts once a second stall agrees. Each
    /// string does this once, on its own: to the stop, away, back to the stop, and away. If the
    /// two stalls disagree it reports that and doesn't try again.
    pub fn home(&mut self, strings: &[usize]) -> Result<Vec<HomeResult>> {
        let mut outcomes: HashMap<usize, HomeOutcome> = HashMap::new();
        let mut running: HashMap<u64, (usize, HomeLeg)> = HashMap::new();
        for string in strings {
            // A guessed position may be short of the real one, so the search covers the whole travel
            self.last_known[*string] = self.positions[*string].filter(|_| !self.guessed[*string]);
            self.home_details[*string] = HomeDetail { expected: self.position(*string), ..Default::default() };
            self.positions[*string] = None;
            self.lost_travel[*string] = 0;
            self.jam_guesses[*string] = None;
            self.guessed[*string] = false;
        }
        for string in strings {
            let requested = self.cw_move(*string, self.home_reach(*string), true);
            running.insert(self.controller.start_move(requested)?, (*string, HomeLeg::ToStop));
        }

        while !running.is_empty() {
            for (ticket, result) in self.controller.finished_moves()? {
                let Some((string, leg)) = running.remove(&ticket) else {
                    continue;
                };
                let next = match self.next_home_leg(leg, &result) {
                    Ok(next) => next,
                    Err(outcome) => {
                        outcomes.insert(string, outcome);
                        continue;
                    }
                };
                let requested = match next {
                    HomeLeg::Away { .. } | HomeLeg::Leave { .. } => self.escape_move(string),
                    HomeLeg::Check { moved_away } => {
                        let distance = (moved_away / MICROSTEPS_PER_FULL_STEP) as u32;
                        self.cw_move(string, distance + self.tolerance_steps + self.stallguard_off_steps, false)
                    }
                    HomeLeg::ToStop => unreachable!("homing only goes to the stop once"),
                };
                running.insert(self.controller.start_move(requested)?, (string, next));
            }
        }

        Ok(strings.iter().map(|string| {
            let outcome = outcomes.get(string).copied().unwrap_or(HomeOutcome::NoResponse);
            if outcome != HomeOutcome::Homed {
                self.faulted[*string] = true;
            }
            HomeResult { string: *string, outcome }
        }).collect())
    }

    // What a string does after a leg of homing, or how homing ended for it
    fn next_home_leg(&mut self, leg: HomeLeg, result: &MoveResult) -> std::result::Result<HomeLeg, HomeOutcome> {
        let distance = result.microsteps.unwrap_or(0).abs();
        match (leg, result.outcome) {
            (HomeLeg::ToStop, MoveOutcome::Stalled) => {
                self.home_details[result.motor].first_stall = Some(distance as f32 / MICROSTEPS_PER_FULL_STEP as f32);
                Ok(HomeLeg::Away { moved: 0, retried: false })
            }
            // It went past where the stop should be, so it may be pressing on it
            (HomeLeg::ToStop, MoveOutcome::Completed) => {
                Ok(HomeLeg::Leave { outcome: HomeOutcome::NeverStalled, moved: 0, retried: false })
            }
            // One stall leaving the stop could be a false trip, so it tries once more before
            // calling it a jam. That only ever moves away from the stop, so it's not forced harder.
            (HomeLeg::Away { moved, retried: false }, MoveOutcome::Stalled) => {
                Ok(HomeLeg::Away { moved: moved + distance, retried: true })
            }
            (HomeLeg::Leave { outcome, moved, retried: false }, MoveOutcome::Stalled) => {
                Ok(HomeLeg::Leave { outcome, moved: moved + distance, retried: true })
            }
            // Both legs set off from the stop, so if it was found, the steps counted since then
            // say roughly where the string is
            (HomeLeg::Away { moved, .. } | HomeLeg::Leave { moved, .. }, MoveOutcome::Stalled) => {
                if self.home_details[result.motor].first_stall.is_some() {
                    self.jam_guesses[result.motor] = Some(moved + distance);
                }
                Err(HomeOutcome::Jammed)
            }
            (HomeLeg::Away { moved, .. }, MoveOutcome::Completed) => Ok(HomeLeg::Check { moved_away: moved + distance }),
            (HomeLeg::Check { moved_away }, MoveOutcome::Stalled) => {
                self.home_details[result.motor].check_stall = Some(distance as f32 / MICROSTEPS_PER_FULL_STEP as f32);
                let outcome = if self.agrees_with_first_stall(result, moved_away) { HomeOutcome::Homed } else { HomeOutcome::Unverified };
                Ok(HomeLeg::Leave { outcome, moved: 0, retried: false })
            }
            // Probably pressing on the stop, so it has to leave
            (HomeLeg::Check { .. }, MoveOutcome::Completed) => {
                Ok(HomeLeg::Leave { outcome: HomeOutcome::Unverified, moved: 0, retried: false })
            }
            (HomeLeg::Leave { outcome, moved, .. }, MoveOutcome::Completed) => {
                if outcome == HomeOutcome::Homed {
                    self.positions[result.motor] = Some(moved + distance);
                    self.faulted[result.motor] = false;
                }
                Err(outcome)
            }
            _ => Err(HomeOutcome::NoResponse),
        }
    }

    /// Runs into the CW stop and stays there, for tightening a string at its far end. Unlike `home`
    /// this doesn't check that the stall was real, so the position it sets is only a best guess
    /// until the next `home`. Returns which strings stalled.
    pub fn run_to_stop(&mut self, strings: &[usize]) -> Result<Vec<HomeResult>> {
        let moves: Vec<MotorMove> = strings.iter()
            .map(|s| self.cw_move(*s, self.motor_range[*s] + self.tolerance_steps, true))
            .collect();
        Ok(self.controller.run_moves(&moves)?.iter().map(|result| {
            let outcome = match result.outcome {
                MoveOutcome::Stalled => {
                    self.positions[result.motor] = Some(0);
                    HomeOutcome::Homed
                }
                MoveOutcome::Completed => {
                    self.positions[result.motor] = None;
                    HomeOutcome::NeverStalled
                }
                _ => {
                    self.positions[result.motor] = None;
                    HomeOutcome::NoResponse
                }
            };
            HomeResult { string: result.motor, outcome }
        }).collect())
    }

    /// Moves strings on direct command. Unlike `move_by` this works without a known position, and
    /// a stall just leaves the position unknown rather than re-homing, since someone's watching.
    pub fn move_manually(&mut self, requests: &[ManualMove]) -> Result<Vec<ManualResult>> {
        let mut moves = Vec::with_capacity(requests.len());
        let mut limited = vec![false; self.positions.len()];
        let mut skipped = Vec::new();
        for request in requests {
            ensure!(request.string < self.positions.len(), "string {} requested, but there are only {}", request.string, self.positions.len());
            let mut full_steps = request.full_steps;
            if let (Some(position), false) = (self.positions[request.string], request.force) {
                let sign = if request.direction == Direction::Ccw { 1 } else { -1 };
                let target = position + sign * full_steps as i64 * MICROSTEPS_PER_FULL_STEP;
                let (lowest, highest) = self.soft_limits(request.string);
                // Only the limit it's moving towards applies, so a motor inside a margin can
                // still move out by exactly what was asked, and can't go further in
                let allowed = if sign > 0 { target.min(highest.max(position)) } else { target.max(lowest.min(position)) };
                limited[request.string] = allowed != target;
                full_steps = ((allowed - position).abs() / MICROSTEPS_PER_FULL_STEP) as u32;
            }
            if full_steps == 0 {
                skipped.push(request.string);
                continue;
            }
            let stallguard = request.direction == Direction::Cw || request.stallguard_ccw;
            moves.push(MotorMove { motor: request.string, direction: request.direction, full_steps, stallguard, spaced: false, keep_slot: false });
        }

        let mut outcomes = HashMap::new();
        for result in self.controller.run_moves(&moves)? {
            // The firmware counts CW as positive, and CW is towards position 0
            let moved = result.microsteps.map(|microsteps| -microsteps);
            match (result.outcome, moved) {
                (MoveOutcome::Completed | MoveOutcome::TimedOut | MoveOutcome::NotStarted, Some(moved)) => {
                    self.positions[result.motor] = self.positions[result.motor].map(|p| p + moved);
                }
                _ => self.positions[result.motor] = None,
            }
            outcomes.insert(result.motor, (result.outcome, moved));
        }

        Ok(requests.iter().map(|request| {
            let (outcome, moved) = outcomes.get(&request.string).copied().unwrap_or((MoveOutcome::NotStarted, Some(0)));
            ManualResult {
                string: request.string,
                outcome,
                moved: moved.map(|m| m as f32 / MICROSTEPS_PER_FULL_STEP as f32),
                position: self.position(request.string),
                limited: limited[request.string],
            }
        }).collect())
    }

    /// Backs strings whose homing jammed `jam_back_off_steps` away from the stop, short of the
    /// soft limit, with StallGuard on to notice if they jam again. The steps counted are added to
    /// where homing left them. Returns how each move ended. A string without a count to go on
    /// doesn't move and isn't listed.
    pub fn back_off_jammed(&mut self, strings: &[usize]) -> Result<Vec<(usize, MoveOutcome)>> {
        let mut moves = Vec::with_capacity(strings.len());
        for string in strings {
            let Some(guess) = self.jam_guesses[*string] else { continue };
            let (_, highest) = self.soft_limits(*string);
            let room = ((highest - guess).max(0) / MICROSTEPS_PER_FULL_STEP) as u32;
            let full_steps = self.jam_back_off_steps.min(room);
            if full_steps > 0 {
                moves.push(MotorMove { motor: *string, direction: Direction::Ccw, full_steps, stallguard: true, spaced: true, keep_slot: false });
            }
        }
        let mut outcomes = Vec::with_capacity(moves.len());
        for result in self.controller.run_moves(&moves)? {
            match (result.outcome, result.microsteps) {
                // The firmware counts CW as positive, and CW is towards the stop
                (MoveOutcome::Completed | MoveOutcome::Stalled | MoveOutcome::TimedOut, Some(microsteps)) => {
                    self.jam_guesses[result.motor] = self.jam_guesses[result.motor].map(|guess| guess - microsteps);
                }
                _ => self.jam_guesses[result.motor] = None,
            }
            outcomes.push((result.motor, result.outcome));
        }
        Ok(outcomes)
    }

    /// Takes a jammed string's counted position as its position, so it moves like a homed one.
    /// It was never checked against the stop, so the next `home` searches the whole travel.
    /// Returns false if there's no count to go on.
    pub fn trust_jam_guess(&mut self, string: usize) -> bool {
        let Some(guess) = self.jam_guesses[string] else { return false };
        self.positions[string] = Some(guess);
        self.faulted[string] = false;
        self.guessed[string] = true;
        self.lost_travel[string] = 0;
        true
    }

    pub fn home_detail(&self, string: usize) -> HomeDetail {
        self.home_details[string]
    }

    pub fn num_strings(&self) -> usize {
        self.positions.len()
    }

    pub fn is_faulted(&self, string: usize) -> bool {
        self.faulted[string]
    }

    /// Mid-travel of a string in full steps, and the soft limits around it.
    pub fn travel(&self, string: usize) -> (f32, f32, f32) {
        let (lowest, highest) = self.soft_limits(string);
        let scale = MICROSTEPS_PER_FULL_STEP as f32;
        (lowest as f32 / scale, self.motor_range[string] as f32 / 2.0, highest as f32 / scale)
    }

    pub fn motor_range(&self) -> &[u32] {
        &self.motor_range
    }

    pub fn controller_mut(&mut self) -> &mut M {
        &mut self.controller
    }

    /// Moves strings by the requested amounts, staying inside the soft limits, and waits until
    /// they've finished. Any string whose position stopped being trustworthy is homed again
    /// and returned to where it was before this returns, which can take a while.
    pub fn move_by(&mut self, requests: &[TunerMove]) -> Result<Vec<TunerResult>> {
        self.move_by_spaced(requests, false, false)
    }

    /// Like `move_by`, but a string whose position is unknown moves too, since that can clear a
    /// jam. Without a position the soft limits can't apply, so StallGuard stays on in both
    /// directions and it stays within `lost_travel_steps` of where it was lost. A stall just
    /// ends the move: it only finds out where it is at the next `home`.
    pub fn move_by_including_lost(&mut self, requests: &[TunerMove]) -> Result<Vec<TunerResult>> {
        self.move_by_spaced(requests, false, true)
    }

    fn move_by_spaced(&mut self, requests: &[TunerMove], spaced: bool, move_lost: bool) -> Result<Vec<TunerResult>> {
        let before = self.positions.clone();
        let mut limited = vec![false; self.positions.len()];
        let mut events = vec![TunerEvent::Normal; self.positions.len()];
        let mut moves = Vec::with_capacity(requests.len());
        let mut moved_lost = vec![false; self.positions.len()];

        for request in requests {
            let string = request.string;
            ensure!(string < self.positions.len(), "string {string} requested, but there are only {}", self.positions.len());
            let Some(position) = self.positions[string].filter(|_| !self.faulted[string]) else {
                events[string] = TunerEvent::NotHomed;
                if move_lost {
                    let travel = self.lost_travel[string];
                    let target = travel + request.steps as i64 * MICROSTEPS_PER_FULL_STEP;
                    let full_steps = (target.clamp(-self.lost_travel_limit, self.lost_travel_limit) - travel) / MICROSTEPS_PER_FULL_STEP;
                    if full_steps != 0 {
                        let direction = if full_steps > 0 { Direction::Ccw } else { Direction::Cw };
                        moves.push(MotorMove { motor: string, direction, full_steps: full_steps.unsigned_abs() as u32, stallguard: true, spaced, keep_slot: false });
                        moved_lost[string] = true;
                    }
                }
                continue;
            };
            let target = position + request.steps as i64 * MICROSTEPS_PER_FULL_STEP;
            let (lowest, highest) = self.soft_limits(string);
            let allowed = target.clamp(lowest, highest);
            limited[string] = allowed != target;
            let full_steps = (allowed - position) / MICROSTEPS_PER_FULL_STEP;
            if full_steps != 0 {
                moves.push(self.signed_move(string, full_steps, spaced));
            }
        }

        let results = self.controller.run_moves(&moves)?;
        let mut lost = Vec::new();
        for result in &results {
            if moved_lost[result.motor] {
                // The firmware counts CW as positive, and CW is towards the stop
                self.lost_travel[result.motor] -= result.microsteps.unwrap_or(0);
                events[result.motor] = TunerEvent::MovedWhileLost(result.outcome);
                continue;
            }
            match (result.outcome, result.microsteps) {
                (MoveOutcome::Completed | MoveOutcome::TimedOut, Some(microsteps)) => {
                    // The firmware counts CW as positive, and CW is towards position 0
                    let position = self.positions[result.motor].expect("only known positions were moved");
                    self.positions[result.motor] = Some(position - microsteps);
                }
                (MoveOutcome::Refused, _) => {
                    self.positions[result.motor] = None;
                    self.faulted[result.motor] = true;
                    events[result.motor] = TunerEvent::Faulted(HomeOutcome::NoResponse);
                }
                (MoveOutcome::NotStarted, _) => {}
                _ => {
                    events[result.motor] = TunerEvent::Rehomed(result.outcome);
                    lost.push(result.motor);
                }
            }
        }

        if !lost.is_empty() {
            self.rehome_and_return(&lost, &before, &mut events)?;
        }

        Ok(requests.iter().map(|request| TunerResult {
            string: request.string,
            position: self.position(request.string),
            limited: limited[request.string],
            event: events[request.string],
        }).collect())
    }

    /// Moves strings to absolute positions in full steps from the CW stop, within the soft
    /// limits. Used for starting positions, so anything unusual is left for the caller to see.
    pub fn move_to(&mut self, targets: &[(usize, f32)]) -> Result<Vec<TunerResult>> {
        let requests: Vec<TunerMove> = targets.iter().map(|(string, target)| {
            let current = self.position(*string).unwrap_or(*target);
            TunerMove { string: *string, steps: (*target - current).round() as i32 }
        }).collect();
        let mut results = self.move_by_spaced(&requests, true, false)?;

        // A string that was re-homed on the way went back to where it set off from, so it
        // still has the whole distance to go. It gets one more try.
        let again: Vec<TunerMove> = results.iter()
            .filter(|result| matches!(result.event, TunerEvent::Rehomed(_)))
            .filter_map(|result| {
                let target = targets.iter().find(|(string, _)| *string == result.string)?.1;
                Some(TunerMove { string: result.string, steps: (target - result.position?).round() as i32 })
            })
            .collect();
        for retried in self.move_by_spaced(&again, true, false)? {
            if let Some(result) = results.iter_mut().find(|result| result.string == retried.string) {
                // Remember that it happened, unless the second try went wrong as well
                let event = if retried.event == TunerEvent::Normal { result.event } else { retried.event };
                *result = TunerResult { event, ..retried };
            }
        }
        Ok(results)
    }

    fn rehome_and_return(
        &mut self,
        lost: &[usize],
        before: &[Option<i64>],
        events: &mut [TunerEvent],
    ) -> Result<()> {
        let mut homed = Vec::new();
        for result in self.home(lost)? {
            if result.outcome == HomeOutcome::Homed {
                homed.push(result.string);
            } else {
                events[result.string] = TunerEvent::Faulted(result.outcome);
            }
        }

        let mut moves = Vec::with_capacity(homed.len());
        for string in homed {
            let position = self.positions[string].expect("just homed");
            let (lowest, highest) = self.soft_limits(string);
            let target = before[string].unwrap_or(position).clamp(lowest, highest);
            let full_steps = (target - position) / MICROSTEPS_PER_FULL_STEP;
            if full_steps != 0 {
                moves.push(self.signed_move(string, full_steps, true));
            }
        }
        for result in self.controller.run_moves(&moves)? {
            match (result.outcome, result.microsteps) {
                (MoveOutcome::Completed | MoveOutcome::TimedOut, Some(microsteps)) => {
                    let position = self.positions[result.motor].expect("just homed");
                    self.positions[result.motor] = Some(position - microsteps);
                }
                _ => {
                    self.positions[result.motor] = None;
                    events[result.motor] = TunerEvent::ReturnFailed(result.outcome);
                }
            }
        }
        Ok(())
    }

    fn soft_limits(&self, string: usize) -> (i64, i64) {
        let lowest = self.cw_safety_margin as i64;
        let highest = self.motor_range[string] as i64 - self.ccw_safety_margin as i64;
        (lowest * MICROSTEPS_PER_FULL_STEP, highest * MICROSTEPS_PER_FULL_STEP)
    }

    // How far to run towards the stop, in full steps. With a known position it only goes a
    // little past where the stop should be, which limits the grinding if StallGuard misses it.
    // A forced move, like 'release', can take a motor past its travel, and then it has that
    // much further to come back.
    fn home_reach(&self, string: usize) -> u32 {
        let full_range = self.motor_range[string] + self.tolerance_steps;
        match self.last_known[string] {
            Some(position) => {
                let expected = (position.max(0) / MICROSTEPS_PER_FULL_STEP) as u32;
                let reach = expected + self.escape_steps + 2 * self.tolerance_steps;
                if expected <= self.motor_range[string] { reach.min(full_range) } else { reach }
            }
            None => full_range,
        }
    }

    fn agrees_with_first_stall(&self, result: &MoveResult, moved_away: i64) -> bool {
        let Some(microsteps) = result.microsteps else {
            return false;
        };
        let tolerance = self.tolerance_steps as i64 * MICROSTEPS_PER_FULL_STEP;
        (microsteps.abs() - moved_away).abs() <= tolerance
    }

    fn cw_move(&self, string: usize, full_steps: u32, spaced: bool) -> MotorMove {
        MotorMove { motor: string, direction: Direction::Cw, full_steps, stallguard: true, spaced, keep_slot: true }
    }

    fn escape_move(&self, string: usize) -> MotorMove {
        MotorMove { motor: string, direction: Direction::Ccw, full_steps: self.escape_steps, stallguard: true, spaced: false, keep_slot: true }
    }

    // CW always keeps StallGuard on, since it runs towards the stop. CCW has no stop to hit,
    // so a stall there is a false trip, unless the tuner is jammed at the stop: near it, leave it on.
    fn signed_move(&self, string: usize, full_steps: i64, spaced: bool) -> MotorMove {
        let near_stop = self.positions[string]
            .is_none_or(|p| p < self.escape_steps as i64 * MICROSTEPS_PER_FULL_STEP);
        if full_steps > 0 {
            MotorMove { motor: string, direction: Direction::Ccw, full_steps: full_steps as u32, stallguard: near_stop, spaced, keep_slot: false }
        } else {
            MotorMove { motor: string, direction: Direction::Cw, full_steps: -full_steps as u32, stallguard: true, spaced, keep_slot: false }
        }
    }
}

// How far the firmware runs with StallGuard off at the end of a move, in full steps: it
// switches off 30% before the deceleration distance, which is speed^2 / (2 * acceleration).
fn stallguard_off_steps(speed: u32, acceleration: u32) -> u32 {
    let deceleration = (speed * speed) as f32 / (2.0 * acceleration as f32);
    (deceleration * 1.3).ceil() as u32
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::Config;
    use crate::motors::BoardLink;
    use crate::motors::tests::pipe;
    use std::io::{ErrorKind, Read, Write};
    use std::sync::{Arc, Mutex};

    // StallGuard needs this many steps to arm, then this many more to confirm a stall
    const ARM_STEPS: i64 = 240;
    const DETECT_STEPS: i64 = 50;
    // The firmware turns StallGuard off this far from the end of a move, to decelerate
    const STALLGUARD_OFF_STEPS: i64 = 65;

    /// A simulated tuner with a real position and a real stop at 0.
    #[derive(Default, Clone)]
    pub(crate) struct SimTuner {
        pub(crate) true_position: i64,
        pub(crate) stallguard_on: bool,
        pub(crate) stallguard_broken: bool,
        pub(crate) jammed: bool,
        /// The next moves stall falsely after this many steps
        pub(crate) false_stalls: Vec<i64>,
        /// The same, counting only CW moves
        pub(crate) false_cw_stalls: Vec<i64>,
        /// How many more steps than usual it takes to notice the stop
        pub(crate) stall_lag: i64,
        pub(crate) silent_moves: u32,
        pub(crate) moves: Vec<(bool, i64, bool)>, // (is CW, steps, StallGuard on)
    }

    pub(crate) type SimTuners = Arc<Mutex<HashMap<usize, SimTuner>>>;

    // Follows the firmware's replies, with the motors' physics added
    pub(crate) fn spawn_board(id: u8, tuners: SimTuners, mut rx: impl Read + Send + 'static, mut tx: impl Write + Send + 'static) {
        std::thread::spawn(move || {
            let mut say = move |text: String| {
                let _ = tx.write_all(format!("{text}\n").as_bytes());
            };
            let mut directions: HashMap<usize, i64> = HashMap::new();
            let mut buffer = [0_u8; 256];
            let mut line = Vec::new();
            loop {
                match rx.read(&mut buffer) {
                    Ok(0) => return,
                    Ok(count) => line.extend_from_slice(&buffer[..count]),
                    Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {}
                    Err(_) => return,
                }
                while let Some(end) = line.iter().position(|b| *b == b'\n') {
                    let text = String::from_utf8_lossy(&line[..end]).to_string();
                    line.drain(..=end);
                    let (motor, command) = text.split_once(' ').unwrap();
                    let channel: usize = motor.strip_prefix("MOTOR:").unwrap().parse().unwrap();
                    let (name, value) = command.split_once(':').unwrap();
                    let value: i64 = value.parse().unwrap();
                    let mut tuners = tuners.lock().unwrap();
                    match name {
                        "WHOAMI" => {
                            say("Drivers OK: 1 2 3 4 ".to_string());
                            say(format!("BOARD_ID:{id}"));
                        }
                        "DIR" => {
                            directions.insert(channel, value);
                        }
                        "ALLOW_SG" if channel != 0 => tuners.entry(channel).or_default().stallguard_on = true,
                        "INHIBIT_SG" => tuners.entry(channel).or_default().stallguard_on = false,
                        "STEPS" => {
                            let is_cw = directions[&channel] == 1;
                            let tuner = tuners.entry(channel).or_default();
                            tuner.moves.push((is_cw, value, tuner.stallguard_on));
                            if tuner.silent_moves > 0 {
                                tuner.silent_moves -= 1;
                                continue;
                            }
                            let (pulses, stalled) = run_move(tuner, is_cw, value);
                            if stalled {
                                say(format!("!!! Motor {channel} STALL DETECTED (SG: 12) - Emergency stop"));
                            }
                            let signed = if is_cw { pulses } else { -pulses };
                            say(format!("MOTOR_COMPLETE:{channel}:{}", signed * MICROSTEPS_PER_FULL_STEP));
                        }
                        _ => {}
                    }
                }
            }
        });
    }

    fn run_move(tuner: &mut SimTuner, is_cw: bool, steps: i64) -> (i64, bool) {
        let sensing = tuner.stallguard_on && !tuner.stallguard_broken;
        if is_cw && tuner.stallguard_on && !tuner.false_cw_stalls.is_empty() && tuner.false_cw_stalls[0] < steps {
            let after = tuner.false_cw_stalls.remove(0);
            tuner.true_position = (tuner.true_position - after).max(0);
            return (after, true);
        }
        if tuner.stallguard_on && !tuner.false_stalls.is_empty() && tuner.false_stalls[0] < steps {
            let after = tuner.false_stalls.remove(0);
            let moved = if is_cw { -after } else { after };
            if !tuner.jammed {
                tuner.true_position = (tuner.true_position + moved).max(0);
            }
            return (after, true);
        }
        if is_cw {
            let detect_at = tuner.true_position.max(ARM_STEPS) + DETECT_STEPS + tuner.stall_lag;
            if sensing && steps - STALLGUARD_OFF_STEPS >= detect_at {
                tuner.true_position = 0;
                return (detect_at, true);
            }
            tuner.true_position = (tuner.true_position - steps).max(0);
            (steps, false)
        } else if tuner.jammed {
            let detect_at = ARM_STEPS + DETECT_STEPS;
            if sensing && steps >= detect_at {
                return (detect_at, true);
            }
            (steps, false)
        } else {
            tuner.true_position += steps;
            (steps, false)
        }
    }

    struct Rig {
        tuners: Tuners,
        board_1: SimTuners,
    }

    impl Rig {
        // Two strings, 0 and 2, both on board 1 as its motors 1 and 2. Board 2 stays unused.
        fn new(start: [i64; 2]) -> Self {
            let mut config = Config::default().motors;
            config.boot_timeout_secs = 1.0;
            config.move_timeout_margin_secs = 0.0;
            config.stop_timeout_secs = 0.05;
            config.min_start_gap_secs = 0.0;
            config.long_move_start_gap_secs = 0.0;
            config.motor_range = vec![8500, 8500, 8500, 8500];
            let board_1: SimTuners = Arc::new(Mutex::new(HashMap::new()));
            for (channel, position) in [(1, start[0]), (2, start[1])] {
                board_1.lock().unwrap().insert(channel, SimTuner { true_position: position, ..Default::default() });
            }
            let mut links = Vec::new();
            for id in [1_u8, 2] {
                let (to_board, from_host) = pipe();
                let (to_host, from_board) = pipe();
                let shared = if id == 1 { board_1.clone() } else { Arc::new(Mutex::new(HashMap::new())) };
                spawn_board(id, shared, from_host, to_host);
                links.push(BoardLink {
                    port_name: format!("sim{id}"),
                    reader: Box::new(from_board),
                    writer: Box::new(to_board),
                });
            }
            let controller = MotorController::from_links(links, &config, 4).unwrap();
            Self { tuners: Tuners::new(controller, &config, 4).unwrap(), board_1 }
        }

        fn sim(&self, channel: usize) -> SimTuner {
            self.board_1.lock().unwrap()[&channel].clone()
        }

        fn change(&self, channel: usize, change: impl FnOnce(&mut SimTuner)) {
            change(self.board_1.lock().unwrap().get_mut(&channel).unwrap());
        }

        fn homed(start: [i64; 2]) -> Self {
            let mut rig = Self::new(start);
            let results = rig.tuners.home(&[0, 2]).unwrap();
            assert!(results.iter().all(|r| r.outcome == HomeOutcome::Homed), "{results:?}");
            rig
        }
    }

    #[test]
    fn a_counted_position_after_a_jam_is_used_but_the_next_homing_searches_everywhere() {
        // Finds the stop, then leaving it stalls twice, 550 steps out
        let mut rig = Rig::new([3000, 1000]);
        rig.change(1, |t| t.false_stalls = vec![3050, 300, 250]);
        assert_eq!(rig.tuners.home(&[0]).unwrap()[0].outcome, HomeOutcome::Jammed);
        assert_eq!(rig.tuners.back_off_jammed(&[0, 2]).unwrap(), vec![(0, MoveOutcome::Completed)], "string 2 has no count");
        assert!(rig.tuners.trust_jam_guess(0));
        assert!(!rig.tuners.trust_jam_guess(2));
        assert_eq!(rig.tuners.position(0), Some(2550.0));
        assert_eq!(rig.sim(1).true_position, 2550);

        assert_eq!(rig.tuners.home(&[0]).unwrap()[0].outcome, HomeOutcome::Homed);
        let homing_reach = rig.sim(1).moves.iter().rev().find(|(is_cw, steps, _)| *is_cw && *steps > 2000).unwrap().1;
        assert_eq!(homing_reach, 8500 + 150, "the whole travel, not just past the counted position");
        // Homing clears the count
        assert!(!rig.tuners.trust_jam_guess(0));
    }

    #[test]
    fn nothing_moves_until_homed() {
        let mut rig = Rig::new([1000, 1000]);
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 100 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::NotHomed);
        assert_eq!(results[0].position, None);
        assert!(rig.sim(1).moves.is_empty());
    }

    #[test]
    fn a_stall_noticed_late_on_the_way_back_still_counts() {
        // 150 steps past the expected distance, the most the tolerance allows, and past where
        // StallGuard would switch off if the move ended at that same distance
        let mut rig = Rig::new([3000, 3000]);
        rig.board_1.lock().unwrap().get_mut(&1).unwrap().stall_lag = 100;
        let results = rig.tuners.home(&[0]).unwrap();
        assert_eq!(results[0].outcome, HomeOutcome::Homed);
        assert_eq!(rig.tuners.position(0), Some(400.0));
        // Stop, away, stop, away: no retries
        assert_eq!(rig.sim(1).moves.len(), 4, "{:?}", rig.sim(1).moves);
    }

    #[test]
    fn a_missed_stall_is_reported_and_not_tried_again() {
        // Noticed from a long run at the stop, but never within a return trip
        let mut rig = Rig::new([3000, 3000]);
        rig.board_1.lock().unwrap().get_mut(&1).unwrap().stall_lag = 300;
        let results = rig.tuners.home(&[0]).unwrap();
        assert_eq!(results[0].outcome, HomeOutcome::Unverified);
        // To the stop, away, back, and away from it for good
        let moves = rig.sim(1).moves.clone();
        assert_eq!(moves.iter().map(|m| m.0).collect::<Vec<_>>(), [true, false, true, false], "{moves:?}");
        assert_eq!(rig.sim(1).true_position, 400, "it should end up away from the stop");
    }

    #[test]
    fn one_string_failing_does_not_hold_up_or_repeat_the_other() {
        let mut rig = Rig::new([3000, 3000]);
        rig.board_1.lock().unwrap().get_mut(&1).unwrap().stall_lag = 300;
        let results = rig.tuners.home(&[0, 2]).unwrap();
        assert_eq!(results[0].outcome, HomeOutcome::Unverified);
        assert_eq!(results[1].outcome, HomeOutcome::Homed);
        assert_eq!(rig.sim(1).moves.len(), 4);
        assert_eq!(rig.sim(2).moves.len(), 4);
    }

    #[test]
    fn stallguard_stays_on_through_the_whole_tolerance() {
        // The firmware's own figures at the default speed and acceleration
        assert_eq!(stallguard_off_steps(200, 400), 65);
    }

    #[test]
    fn homing_finds_the_stop_from_anywhere() {
        for start in [0, 100, 3000, 8400] {
            let rig = Rig::homed([start, start / 2]);
            assert_eq!(rig.tuners.position(0), Some(400.0), "start {start}");
            assert_eq!(rig.sim(1).true_position, 400, "start {start}");
            assert_eq!(rig.sim(2).true_position, 400, "start {start}");
        }
    }

    #[test]
    fn a_false_stall_is_not_believed() {
        let mut rig = Rig::new([3000, 3000]);
        rig.change(1, |t| t.false_stalls = vec![500]);
        let results = rig.tuners.home(&[0]).unwrap();
        assert_eq!(results[0].outcome, HomeOutcome::Unverified);
        assert_eq!(rig.tuners.position(0), None);
        assert!(rig.tuners.is_faulted(0));
        // Homing again, once it behaves, puts it right
        assert_eq!(rig.tuners.home(&[0]).unwrap()[0].outcome, HomeOutcome::Homed);
        assert_eq!(rig.sim(1).true_position, 400);
    }

    #[test]
    fn a_false_stall_on_the_check_is_not_believed() {
        let mut rig = Rig::new([3000, 3000]);
        // Reaches the real stop first, then trips falsely on the way back to check it
        rig.change(1, |t| t.false_cw_stalls = vec![6000, 100]);
        let results = rig.tuners.home(&[0]).unwrap();
        assert_eq!(results[0].outcome, HomeOutcome::Unverified);
        assert_eq!(rig.tuners.position(0), None);
    }

    #[test]
    fn one_false_trip_leaving_the_stop_is_not_a_jam() {
        let mut rig = Rig::new([3000, 3000]);
        // Reaches the real stop first, then trips falsely while backing off it
        rig.change(1, |t| t.false_stalls = vec![6000, 100]);
        let results = rig.tuners.home(&[0]).unwrap();
        assert_eq!(results[0].outcome, HomeOutcome::Homed);
        assert_eq!(rig.tuners.position(0), Some(400.0));
        assert_eq!(rig.sim(1).true_position, 400);
    }

    #[test]
    fn homing_gives_up_if_stallguard_never_fires() {
        let mut rig = Rig::new([3000, 3000]);
        rig.change(1, |t| t.stallguard_broken = true);
        let results = rig.tuners.home(&[0]).unwrap();
        assert_eq!(results[0].outcome, HomeOutcome::NeverStalled);
        assert_eq!(rig.tuners.position(0), None);
        // It can't run on indefinitely: every move stays within one full travel
        assert!(rig.sim(1).moves.iter().all(|(_, steps, _)| *steps <= 8650));
        // And it stays out of use until homing succeeds
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 100 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::NotHomed);
    }

    #[test]
    fn homing_reports_a_jammed_tuner() {
        let mut rig = Rig::new([0, 1000]);
        rig.change(1, |t| t.jammed = true);
        let results = rig.tuners.home(&[0, 2]).unwrap();
        assert_eq!(results[0], HomeResult { string: 0, outcome: HomeOutcome::Jammed });
        assert_eq!(results[1], HomeResult { string: 2, outcome: HomeOutcome::Homed });
        assert_eq!(rig.tuners.position(0), None);
    }

    #[test]
    fn homing_a_known_string_goes_only_a_little_past_the_stop_first() {
        let mut rig = Rig::homed([1000, 1000]);
        rig.tuners.move_by(&[TunerMove { string: 0, steps: 600 }]).unwrap();
        rig.change(1, |t| t.moves.clear());
        rig.tuners.home(&[0]).unwrap();
        // Position 1000, plus the escape distance, plus twice the tolerance
        assert_eq!(rig.sim(1).moves[0].1, 1700);
    }

    #[test]
    fn positions_follow_the_reported_steps() {
        let mut rig = Rig::homed([1000, 1000]);
        let results = rig.tuners.move_by(&[
            TunerMove { string: 0, steps: 300 },
            TunerMove { string: 2, steps: 1000 },
        ]).unwrap();
        assert_eq!(results[0], TunerResult { string: 0, position: Some(700.0), limited: false, event: TunerEvent::Normal });
        assert_eq!(results[1].position, Some(1400.0));
        let results = rig.tuners.move_by(&[TunerMove { string: 2, steps: -500 }]).unwrap();
        assert_eq!(results[0].position, Some(900.0));
        assert_eq!(rig.sim(2).true_position, 900);
    }

    #[test]
    fn soft_limits_shorten_moves_at_both_ends() {
        let mut rig = Rig::homed([1000, 1000]);
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: -5000 }]).unwrap();
        assert_eq!(results[0].position, Some(200.0));
        assert!(results[0].limited);
        assert_eq!(rig.sim(1).true_position, 200);

        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 20000 }]).unwrap();
        assert_eq!(results[0].position, Some(8300.0));
        assert!(results[0].limited);

        // Already at the limit: no move goes out at all
        let count = rig.sim(1).moves.len();
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 50 }]).unwrap();
        assert_eq!(results[0].position, Some(8300.0));
        assert!(results[0].limited);
        assert_eq!(rig.sim(1).moves.len(), count);
    }

    #[test]
    fn stallguard_follows_direction_and_distance_from_the_stop() {
        let mut rig = Rig::homed([1000, 1000]);
        rig.tuners.move_by(&[TunerMove { string: 0, steps: -100 }]).unwrap();
        rig.tuners.move_by(&[TunerMove { string: 0, steps: 50 }]).unwrap();
        assert_eq!(rig.sim(1).moves.last(), Some(&(false, 50, true)), "CCW from inside the escape distance");
        rig.tuners.move_by(&[TunerMove { string: 0, steps: 50 }]).unwrap();
        rig.tuners.move_by(&[TunerMove { string: 0, steps: 100 }]).unwrap();
        assert_eq!(rig.sim(1).moves.last(), Some(&(false, 100, false)), "CCW from the escape distance or further");
        rig.tuners.move_by(&[TunerMove { string: 0, steps: -100 }]).unwrap();
        assert_eq!(rig.sim(1).moves.last(), Some(&(true, 100, true)), "CW is always on");
    }

    #[test]
    fn a_false_stall_rehomes_and_returns_to_the_same_place() {
        let mut rig = Rig::homed([3000, 3000]);
        rig.tuners.move_by(&[TunerMove { string: 0, steps: 2000 }]).unwrap();
        rig.change(1, |t| t.false_stalls = vec![100]);
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: -500 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::Rehomed(MoveOutcome::Stalled));
        assert_eq!(results[0].position, Some(2400.0));
        assert_eq!(rig.sim(1).true_position, 2400);
    }

    // The old code's bug: this stall didn't correct the position
    #[test]
    fn hitting_the_stop_early_corrects_the_position() {
        let mut rig = Rig::homed([3000, 3000]);
        rig.tuners.move_by(&[TunerMove { string: 0, steps: 2000 }]).unwrap();
        // The tuner has really drifted to 600 while we still think it's at 2400
        rig.change(1, |t| t.true_position = 600);
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: -1000 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::Rehomed(MoveOutcome::Stalled));
        assert_eq!(results[0].position, Some(2400.0));
        assert_eq!(rig.sim(1).true_position, 2400, "tracked and true positions agree again");
    }

    #[test]
    fn an_unanswered_move_rehomes() {
        let mut rig = Rig::homed([1000, 1000]);
        rig.change(1, |t| t.silent_moves = 1);
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 10 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::Rehomed(MoveOutcome::Unconfirmed));
        assert_eq!(results[0].position, Some(400.0));
        assert_eq!(rig.sim(1).true_position, 400);
    }

    #[test]
    fn homing_records_where_it_found_the_stop() {
        let mut rig = Rig::homed([3000, 3000]);
        let first = rig.tuners.home_detail(0);
        assert_eq!(first.expected, None, "nothing was known the first time");
        assert!(first.first_stall.unwrap() >= 3000.0, "{first:?}");
        assert!((first.check_stall.unwrap() - 400.0).abs() <= 150.0, "{first:?}");

        rig.tuners.move_by(&[TunerMove { string: 0, steps: 600 }]).unwrap();
        rig.tuners.home(&[0]).unwrap();
        let second = rig.tuners.home_detail(0);
        assert_eq!(second.expected, Some(1000.0));
        assert!((second.first_stall.unwrap() - 1000.0).abs() <= 150.0, "{second:?}");
    }

    #[test]
    fn a_lost_string_can_still_be_moved_within_its_limit() {
        let mut rig = Rig::new([5000, 5000]);
        rig.change(1, |t| t.jammed = true);
        // Never homed, so its position is unknown
        let results = rig.tuners.move_by_including_lost(&[TunerMove { string: 0, steps: 400 }]).unwrap();
        assert!(matches!(results[0].event, TunerEvent::MovedWhileLost(_)), "{results:?}");
        assert_eq!(results[0].position, None);
        assert!(rig.sim(1).stallguard_on, "StallGuard stays on without a known position");
        rig.change(1, |t| t.jammed = false);

        // Goes no further than the limit, whichever way it's asked to go
        let start = rig.sim(1).true_position;
        for _ in 0..5 {
            rig.tuners.move_by_including_lost(&[TunerMove { string: 0, steps: 500 }]).unwrap();
        }
        assert!(rig.sim(1).true_position - start <= 1000, "{}", rig.sim(1).true_position - start);
        for _ in 0..10 {
            rig.tuners.move_by_including_lost(&[TunerMove { string: 0, steps: -500 }]).unwrap();
        }
        assert!(start - rig.sim(1).true_position <= 2000, "{}", start - rig.sim(1).true_position);

        // Plain moves still leave it alone, and homing brings it back
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 100 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::NotHomed);
        assert_eq!(rig.tuners.home(&[0]).unwrap()[0].outcome, HomeOutcome::Homed);
        let results = rig.tuners.move_by_including_lost(&[TunerMove { string: 0, steps: 100 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::Normal);
    }

    #[test]
    fn a_tuner_that_jams_during_a_move_is_taken_out_of_use() {
        let mut rig = Rig::homed([1000, 1000]);
        rig.tuners.move_by(&[TunerMove { string: 0, steps: -100 }]).unwrap();
        rig.change(1, |t| t.jammed = true);
        // Still within the escape distance, so StallGuard stays on and sees the jam
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 300 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::Faulted(HomeOutcome::Jammed));
        assert_eq!(results[0].position, None);
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 300 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::NotHomed);
        // Homing again once it's free puts it back in use
        rig.change(1, |t| t.jammed = false);
        assert_eq!(rig.tuners.home(&[0]).unwrap()[0].outcome, HomeOutcome::Homed);
        let results = rig.tuners.move_by(&[TunerMove { string: 0, steps: 300 }]).unwrap();
        assert_eq!(results[0].event, TunerEvent::Normal);
    }

    #[test]
    fn move_to_goes_to_absolute_positions() {
        let mut rig = Rig::homed([1000, 1000]);
        let results = rig.tuners.move_to(&[(0, 2500.0), (2, 300.0)]).unwrap();
        assert_eq!(results[0].position, Some(2500.0));
        assert_eq!(results[1].position, Some(300.0));
        assert_eq!(rig.sim(2).true_position, 300);
    }

    #[test]
    fn a_false_stall_on_the_way_to_a_start_position_does_not_lose_the_target() {
        let mut rig = Rig::homed([1000, 1000]);
        // Close enough to the stop that StallGuard stays on when leaving it
        rig.tuners.move_by(&[TunerMove { string: 0, steps: -100 }]).unwrap();
        rig.change(1, |t| t.false_stalls = vec![100]);
        let results = rig.tuners.move_to(&[(0, 1500.0)]).unwrap();
        assert!(matches!(results[0].event, TunerEvent::Rehomed(_)), "{results:?}");
        assert_eq!(results[0].position, Some(1500.0));
        assert_eq!(rig.sim(1).true_position, 1500);
    }

    #[test]
    fn leaving_the_home_position_runs_without_stallguard() {
        // Homing has just shown it can leave the stop, and a false stall would only cost time
        let mut rig = Rig::homed([1000, 1000]);
        rig.change(1, |t| t.moves.clear());
        rig.tuners.move_to(&[(0, 1500.0)]).unwrap();
        assert_eq!(rig.sim(1).moves[0], (false, 1100, false));
    }

    #[test]
    fn homing_a_full_board_queues_for_a_free_slot() {
        // Four motors on one board with room for two at a time: everything still gets done
        let mut config = Config::default().motors;
        config.boot_timeout_secs = 1.0;
        config.move_timeout_margin_secs = 0.0;
        config.min_start_gap_secs = 0.0;
        config.long_move_start_gap_secs = 0.0;
        config.max_moving_per_board = 2;
        config.motor_range = vec![8500; 7];
        let board: SimTuners = Arc::new(Mutex::new(HashMap::new()));
        for channel in 1..=4 {
            board.lock().unwrap().insert(channel, SimTuner { true_position: 1000, ..Default::default() });
        }
        let board_2: SimTuners = Arc::new(Mutex::new(HashMap::new()));
        let mut links = Vec::new();
        for (id, shared) in [(1_u8, board.clone()), (2, board_2)] {
            let (to_board, from_host) = pipe();
            let (to_host, from_board) = pipe();
            spawn_board(id, shared, from_host, to_host);
            links.push(BoardLink { port_name: format!("sim{id}"), reader: Box::new(from_board), writer: Box::new(to_board) });
        }
        let controller = MotorController::from_links(links, &config, 7).unwrap();
        let mut tuners = Tuners::new(controller, &config, 7).unwrap();
        let results = tuners.home(&[0, 2, 4, 6]).unwrap();
        assert!(results.iter().all(|r| r.outcome == HomeOutcome::Homed), "{results:?}");
    }

    #[test]
    fn bad_settings_are_refused() {
        let build = |change: fn(&mut MotorConfig)| {
            let mut config = Config::default().motors;
            config.boot_timeout_secs = 1.0;
            change(&mut config);
            let (to_board, from_host) = pipe();
            let (to_host, from_board) = pipe();
            spawn_board(1, Arc::new(Mutex::new(HashMap::new())), from_host, to_host);
            let link = BoardLink { port_name: "sim".to_string(), reader: Box::new(from_board), writer: Box::new(to_board) };
            let controller = MotorController::from_links(vec![link], &config, 1).unwrap();
            Tuners::new(controller, &config, 1).err().map(|e| e.to_string())
        };
        assert_eq!(build(|_| {}), None);
        assert!(build(|c| c.motor_range.clear()).is_some());
        assert!(build(|c| c.home_tolerance_steps = 400).is_some());
        assert!(build(|c| c.cw_safety_margin = 500).is_some());
        assert!(build(|c| c.motor_range = vec![500]).is_some());
    }
}
