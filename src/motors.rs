use crate::config::MotorConfig;
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::collections::{HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The firmware's fixed microstep setting
pub const MICROSTEPS_PER_FULL_STEP: i64 = 256;
pub const NUM_BOARDS: usize = 2;
pub const MOTORS_PER_BOARD: usize = 4;
const WHOAMI_INTERVAL: Duration = Duration::from_millis(500);
const POLL_INTERVAL: Duration = Duration::from_millis(20);
// How long a slot is kept for a motor's next move. Long enough for the caller to answer, and
// short enough that a sequence which has ended just gives it up.
const SLOT_HOLD: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Direction {
    /// Tightens the string, towards the mechanical stop
    Cw,
    /// Slackens the string
    Ccw,
}

/// One requested move. `motor` is the string number, counted from 0.
#[derive(Debug, Clone, Copy)]
pub struct MotorMove {
    pub motor: usize,
    pub direction: Direction,
    pub full_steps: u32,
    pub stallguard: bool,
    /// A long move in homing or a reset: waits `long_move_start_gap_secs` after the last such start
    pub spaced: bool,
    /// Part of a sequence: its slot on the board is kept for the motor's next move
    pub keep_slot: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MoveOutcome {
    Completed,
    Stalled,
    /// Took too long and was stopped. The motor reported where it ended up.
    TimedOut,
    /// Took too long and never reported anything, so its position is unknown
    Unconfirmed,
    /// The board has no working driver for this motor, so it didn't move
    Refused,
    /// Cancelled before it started, so it didn't move
    NotStarted,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveResult {
    pub motor: usize,
    pub outcome: MoveOutcome,
    /// Signed step pulses sent, positive = CW. `None` when the outcome is `Unconfirmed`.
    pub microsteps: Option<i64>,
}

/// Which board and firmware motor number (1-4) a string is on. Strings 0, 2, 4, 6 are on
/// board 0 and strings 1, 3, 5, 7 on board 1. Firmware motor 0 means all motors on the board.
fn board_and_channel(motor: usize) -> (usize, usize) {
    (motor % NUM_BOARDS, motor / NUM_BOARDS + 1)
}

fn motor_from(board: usize, channel: usize) -> Option<usize> {
    (1..=MOTORS_PER_BOARD).contains(&channel).then(|| (channel - 1) * NUM_BOARDS + board)
}

/// How long a move should take with the firmware's acceleration ramp, in seconds.
fn expected_move_secs(full_steps: u32, speed: u32, acceleration: u32) -> f32 {
    let (steps, speed, acceleration) = (full_steps as f32, speed as f32, acceleration as f32);
    let ramp_steps = speed * speed / acceleration; // accelerating plus decelerating
    if steps < ramp_steps {
        2.0 * (steps / acceleration).sqrt() // never reaches full speed
    } else {
        2.0 * speed / acceleration + (steps - ramp_steps) / speed
    }
}

enum ReaderEvent {
    Line(usize, String),
    Closed(usize),
}

/// The write side of one board's connection. The read side runs in its own thread, which
/// sends every line to the controller, tagged with the board index.
struct BoardWriter {
    port_name: String,
    writer: Box<dyn Write + Send>,
}

impl BoardWriter {
    // Deliberately doesn't flush: on a serial port that waits until the bytes have physically
    // left, with no time limit, and a stop command mustn't be able to hang. A plain write
    // goes straight to the operating system, and fails with a timeout if the port is stuck.
    fn send(&mut self, channel: usize, command: &str, value: i64) -> Result<()> {
        let line = format!("MOTOR:{channel} {command}:{value}\n");
        self.writer
            .write_all(line.as_bytes())
            .with_context(|| format!("failed to write to motor board on {}", self.port_name))
    }
}

/// One connection to a board, before we know which board it is.
pub struct BoardLink {
    pub port_name: String,
    pub reader: Box<dyn Read + Send>,
    pub writer: Box<dyn Write + Send>,
}

/// What a board said about itself while starting up.
struct BoardInfo {
    id: usize,
    drivers: Vec<usize>,
}

/// Whether a board can take moves. A rebooting board has lost its settings, so moves wait until
/// it has answered and had them sent again. A lost board's motors are refused from then on.
#[derive(Debug, Clone, Copy, PartialEq)]
enum BoardState {
    Ready,
    Rebooting { since: Instant, last_asked: Option<Instant> },
    Lost,
}

/// A move waiting for its turn to start.
struct QueuedMove {
    batch: u64,
    request: usize,
    requested: MotorMove,
}

/// A move on its way. `stopping` means we've asked the board to stop it.
struct InFlight {
    batch: u64,
    request: usize,
    keep_slot: bool,
    deadline: Instant,
    stalled: bool,
    stopping: bool,
}

/// The moves of one call to `submit`, which end together as far as the caller is concerned.
struct Batch {
    results: Vec<Option<MoveResult>>,
    remaining: usize,
}

/// Runs motor moves. `MotorController` does it directly, and `MotorClient` asks a
/// `MotorService` to, so that commands can run side by side.
pub trait MoveRunner {
    fn run_moves(&mut self, moves: &[MotorMove]) -> Result<Vec<MoveResult>>;
    /// Starts one move without waiting for it. `finished_moves` reports how it ended.
    fn start_move(&mut self, requested: MotorMove) -> Result<u64>;
    /// The moves from `start_move` that have ended since the last call, after a short wait.
    fn finished_moves(&mut self) -> Result<Vec<(u64, MoveResult)>>;
    fn set_speed(&mut self, speed: u32) -> Result<()>;
    fn listen(&mut self, duration: Duration) -> Result<Vec<String>>;
    fn stop_all(&mut self);
}

/// Talks to the two ESP32s. Knows nothing about strings being tuned or where the motors are:
/// it runs moves and reports what happened, and keeping track of positions is left to the caller.
pub struct MotorController {
    boards: [Option<BoardWriter>; NUM_BOARDS],
    board_states: [BoardState; NUM_BOARDS],
    /// Sent to a board again if it reboots
    settings: MotorConfig,
    boot_timeout: Duration,
    /// Which board each reader thread's link turned out to be
    link_boards: Vec<usize>,
    lines_rx: Receiver<ReaderEvent>,
    stop_readers: Arc<AtomicBool>,
    readers: Vec<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    motor_stops: Arc<[AtomicBool; NUM_BOARDS * MOTORS_PER_BOARD]>,
    queues: [VecDeque<QueuedMove>; NUM_BOARDS],
    in_flight: HashMap<usize, InFlight>,
    held_slots: HashMap<usize, Instant>,
    batches: HashMap<u64, Batch>,
    next_batch: u64,
    board_log: Option<(std::fs::File, Instant)>,
    num_motors: usize,
    speed: u32,
    acceleration: u32,
    max_moving_per_board: usize,
    min_start_gap: Duration,
    last_start: [Option<Instant>; NUM_BOARDS],
    long_move_start_gap: Duration,
    last_spaced_start: Option<Instant>,
    next_start_board: usize,
    move_timeout_margin: Duration,
    stop_timeout: Duration,
}

impl MotorController {
    /// Opens the configured ports and prepares the boards for moves.
    pub fn connect(config: &MotorConfig, num_motors: usize) -> Result<Self> {
        let mut links = Vec::with_capacity(config.ports.len());
        for port_name in &config.ports {
            let port = serialport::new(port_name, config.baud_rate)
                .timeout(Duration::from_millis(100))
                .open()
                .with_context(|| format!("failed to open motor board port {port_name}"))?;
            let reader = port
                .try_clone()
                .with_context(|| format!("failed to clone motor board port {port_name}"))?;
            links.push(BoardLink {
                port_name: port_name.clone(),
                reader: Box::new(reader),
                writer: Box::new(port),
            });
        }
        Self::from_links(links, config, num_motors)
    }

    /// Identifies whichever boards are on these links, checks that they can run `num_motors`
    /// motors, and sends them their settings.
    pub fn from_links(links: Vec<BoardLink>, config: &MotorConfig, num_motors: usize) -> Result<Self> {
        ensure!(
            num_motors <= NUM_BOARDS * MOTORS_PER_BOARD,
            "{num_motors} motors requested, but the two boards only have {}",
            NUM_BOARDS * MOTORS_PER_BOARD
        );
        ensure!(config.max_moving_per_board > 0, "max_moving_per_board must be at least 1");

        // Opening a port can reset the board, and its boot text arrives in the same stream
        let (lines_tx, lines_rx) = channel();
        let stop_readers = Arc::new(AtomicBool::new(false));
        let mut writers = Vec::with_capacity(links.len());
        let mut readers = Vec::with_capacity(links.len());
        for (index, link) in links.into_iter().enumerate() {
            readers.push(spawn_reader(index, link.reader, lines_tx.clone(), stop_readers.clone()));
            writers.push(Some(BoardWriter {
                port_name: link.port_name,
                writer: link.writer,
            }));
        }
        drop(lines_tx);

        let boot_timeout = Duration::from_secs_f32(config.boot_timeout_secs);
        let infos = wait_for_boards(&mut writers, &lines_rx, boot_timeout)?;

        // Boards are placed by what they report, so the order of the ports doesn't matter
        let mut boards: [Option<BoardWriter>; NUM_BOARDS] = [None, None];
        let mut drivers: [Vec<usize>; NUM_BOARDS] = [Vec::new(), Vec::new()];
        let mut link_boards = Vec::with_capacity(infos.len());
        for (writer, info) in writers.iter_mut().zip(infos) {
            let writer = writer.take().expect("each link has one writer");
            ensure!(
                info.id == 1 || info.id == 2,
                "motor board on {} has no board ID: send it MOTOR:0 SET_BOARD:1 or MOTOR:0 SET_BOARD:2 once",
                writer.port_name
            );
            ensure!(
                boards[info.id - 1].is_none(),
                "two motor boards report board ID {}: set one of them with MOTOR:0 SET_BOARD",
                info.id
            );
            drivers[info.id - 1] = info.drivers;
            boards[info.id - 1] = Some(writer);
            link_boards.push(info.id - 1);
        }

        for motor in 0..num_motors {
            let (board, channel) = board_and_channel(motor);
            ensure!(
                boards[board].is_some(),
                "motor {motor} needs board {}, which isn't connected",
                board + 1
            );
            ensure!(
                drivers[board].contains(&channel),
                "motor {motor} has no working driver: board {} reports drivers {:?}",
                board + 1,
                drivers[board]
            );
        }

        // Settings don't survive a reboot of the board, so they're always sent
        for board in boards.iter_mut().flatten() {
            send_settings(board, config, config.speed)?;
        }

        Ok(Self {
            boards,
            board_states: [BoardState::Ready; NUM_BOARDS],
            settings: config.clone(),
            boot_timeout,
            link_boards,
            lines_rx,
            stop_readers,
            readers,
            cancel: Arc::new(AtomicBool::new(false)),
            motor_stops: Arc::new(std::array::from_fn(|_| AtomicBool::new(false))),
            queues: [VecDeque::new(), VecDeque::new()],
            in_flight: HashMap::new(),
            held_slots: HashMap::new(),
            batches: HashMap::new(),
            next_batch: 0,
            board_log: None,
            num_motors,
            speed: config.speed,
            acceleration: config.acceleration,
            max_moving_per_board: config.max_moving_per_board,
            min_start_gap: Duration::from_secs_f32(config.min_start_gap_secs),
            last_start: [None, None],
            long_move_start_gap: Duration::from_secs_f32(config.long_move_start_gap_secs),
            last_spaced_start: None,
            next_start_board: 0,
            move_timeout_margin: Duration::from_secs_f32(config.move_timeout_margin_secs),
            stop_timeout: Duration::from_secs_f32(config.stop_timeout_secs),
        })
    }

    /// Runs the moves and waits until every one has ended. On each board, no more than
    /// `max_moving_per_board` run at once and starts are at least `min_start_gap_secs` apart, because
    /// the boards' power supplies can't drive all their motors together. Results are in the order requested.
    /// A board that reboots or goes missing doesn't end the run: its moves come back as
    /// `Unconfirmed` or `Refused`, and the caller decides what to do about those motors.
    /// Setting the `cancel_handle` flag stops running moves and skips
    /// waiting ones, and every further call returns at once until the flag is cleared.
    pub fn run_moves(&mut self, moves: &[MotorMove]) -> Result<Vec<MoveResult>> {
        let result = self.run_batch(moves);
        if result.is_err() {
            self.abandon_moves();
        }
        result
    }

    fn run_batch(&mut self, moves: &[MotorMove]) -> Result<Vec<MoveResult>> {
        let batch = self.submit(moves)?;
        loop {
            if let Some(results) = self.take_finished(batch) {
                return Ok(results);
            }
            self.pump(POLL_INTERVAL)?;
        }
    }

    // Adds moves to the schedule without waiting for them. `pump` then runs them, and
    // `take_finished` gives the results once all of them have ended.
    fn submit(&mut self, moves: &[MotorMove]) -> Result<u64> {
        let mut seen = vec![false; self.num_motors];
        for requested in moves {
            ensure!(
                requested.motor < self.num_motors,
                "motor {} requested, but there are only {} motors",
                requested.motor,
                self.num_motors
            );
            ensure!(!seen[requested.motor], "motor {} requested twice in one step", requested.motor);
            ensure!(requested.full_steps > 0, "motor {} requested a move of 0 steps", requested.motor);
            ensure!(!self.is_scheduled(requested.motor), "motor {} is already moving", requested.motor);
            seen[requested.motor] = true;
        }

        // Anything already waiting about these motors belongs to earlier moves, so it mustn't
        // be read as an answer to these. This has to happen before they go on the schedule.
        while let Ok(event) = self.lines_rx.try_recv() {
            self.apply_event(event)?;
        }

        // With nothing going on, a new run starts from the first motor
        if self.in_flight.is_empty() && self.queues.iter().all(VecDeque::is_empty) {
            self.next_start_board = 0;
        }

        let batch = self.next_batch;
        self.next_batch += 1;
        self.batches.insert(batch, Batch { results: vec![None; moves.len()], remaining: moves.len() });
        for (request, requested) in moves.iter().enumerate() {
            let (board, _) = board_and_channel(requested.motor);
            // A motor in the middle of a sequence goes first, and other moves don't wait behind
            // a long one that's waiting for its turn to start
            let in_sequence = self.held_slots.remove(&requested.motor).is_some();
            let place = if in_sequence {
                0
            } else if requested.spaced {
                self.queues[board].len()
            } else {
                self.queues[board].iter().position(|queued| queued.requested.spaced).unwrap_or(self.queues[board].len())
            };
            self.queues[board].insert(place, QueuedMove { batch, request, requested: *requested });
        }
        Ok(batch)
    }

    fn is_scheduled(&self, motor: usize) -> bool {
        self.in_flight.contains_key(&motor)
            || self.queues.iter().flatten().any(|queued| queued.requested.motor == motor)
    }

    fn take_finished(&mut self, batch: u64) -> Option<Vec<MoveResult>> {
        if self.batches.get(&batch)?.remaining > 0 {
            return None;
        }
        let batch = self.batches.remove(&batch)?;
        Some(batch.results.into_iter().map(|r| r.expect("every move ended")).collect())
    }

    // Moves everything along once: stops what should stop, starts what can start, reads one
    // line from the boards (waiting up to `wait` for it), and deals with overrunning moves.
    fn pump(&mut self, wait: Duration) -> Result<()> {
        self.handle_cancel();
        self.handle_rebooting_boards();
        self.handle_motor_stops()?;
        self.start_waiting_moves()?;
        match self.lines_rx.recv_timeout(wait) {
            Ok(event) => self.apply_event(event)?,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                for board in 0..NUM_BOARDS {
                    self.lose_board(board, "the connection was lost");
                }
            }
        }
        self.handle_deadlines()
    }

    // Asks a rebooting board who it is until it answers. Commands sent while it's starting
    // up wait in its serial buffer, so asking early does no harm.
    fn handle_rebooting_boards(&mut self) {
        for board in 0..NUM_BOARDS {
            let BoardState::Rebooting { since, last_asked } = self.board_states[board] else {
                continue;
            };
            if since.elapsed() >= self.boot_timeout {
                self.lose_board(board, "it didn't come back after rebooting");
            } else if last_asked.is_none_or(|time| time.elapsed() >= WHOAMI_INTERVAL) {
                self.board_states[board] = BoardState::Rebooting { since, last_asked: Some(Instant::now()) };
                self.send_or_lose(board, 0, "WHOAMI", 1);
            }
        }
    }

    // A rebooted board stopped its motors and forgot its settings. Moves it was running are
    // over with an unknown result, and waiting ones wait until it's ready.
    fn handle_reboot(&mut self, board: usize) {
        self.report_board(&format!("Motor board {} rebooted. Its moves in progress are lost", board + 1));
        self.end_moves_in_flight(board);
        self.board_states[board] = BoardState::Rebooting { since: Instant::now(), last_asked: None };
    }

    fn finish_reboot(&mut self, board: usize) {
        let speed = self.speed;
        let writer = self.boards[board].as_mut().expect("only a connected board reboots");
        match send_settings(writer, &self.settings, speed) {
            Ok(()) => {
                self.board_states[board] = BoardState::Ready;
                self.report_board(&format!("Motor board {} is back after rebooting", board + 1));
            }
            Err(_) => self.lose_board(board, "it can't be written to after rebooting"),
        }
    }

    // Everything scheduled on the board ends here, so nothing waits for it
    fn lose_board(&mut self, board: usize, why: &str) {
        if self.boards[board].is_none() || self.board_states[board] == BoardState::Lost {
            return;
        }
        self.report_board(&format!("Motor board {} is out of use: {why}", board + 1));
        self.board_states[board] = BoardState::Lost;
        self.end_moves_in_flight(board);
        self.refuse_waiting_moves(board);
    }

    fn end_moves_in_flight(&mut self, board: usize) {
        self.held_slots.retain(|motor, _| board_and_channel(*motor).0 != board);
        let motors: Vec<usize> = self.in_flight.keys().copied().filter(|m| board_and_channel(*m).0 == board).collect();
        for motor in motors {
            let flight = self.in_flight.remove(&motor).expect("listed from in_flight above");
            self.finish_move(flight.batch, flight.request, MoveResult { motor, outcome: MoveOutcome::Unconfirmed, microsteps: None });
        }
    }

    fn refuse_waiting_moves(&mut self, board: usize) {
        let waiting: Vec<QueuedMove> = self.queues[board].drain(..).collect();
        for queued in waiting {
            let motor = queued.requested.motor;
            self.finish_move(queued.batch, queued.request, MoveResult { motor, outcome: MoveOutcome::Refused, microsteps: Some(0) });
        }
    }

    // A failed write means the board is gone, which is handled like any other lost board
    fn send_or_lose(&mut self, board: usize, channel: usize, command: &str, value: i64) -> bool {
        let writer = self.boards[board].as_mut().expect("only a connected board is written to");
        if writer.send(channel, command, value).is_ok() {
            return true;
        }
        self.lose_board(board, "it can't be written to");
        false
    }

    fn report_board(&mut self, text: &str) {
        eprintln!("{text}");
        self.log_board_line(text);
    }

    // After an error nothing that was scheduled will end normally
    fn abandon_moves(&mut self) {
        self.stop_all();
        self.queues.iter_mut().for_each(VecDeque::clear);
        self.in_flight.clear();
        self.held_slots.clear();
        self.batches.clear();
    }

    fn finish_move(&mut self, batch: u64, request: usize, result: MoveResult) {
        let batch = self.batches.get_mut(&batch).expect("a scheduled move's batch is kept until it ends");
        batch.results[request] = Some(result);
        batch.remaining -= 1;
    }

    /// Writes every move started and everything the boards say to this file, with the time in
    /// seconds, for working out afterwards what happened.
    pub fn log_board_lines_to(&mut self, path: &std::path::Path) -> Result<()> {
        let file = std::fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
        self.board_log = Some((file, Instant::now()));
        Ok(())
    }

    // Losing a log line mustn't stop the motors from being looked after, so errors are ignored
    fn log_board_line(&mut self, text: &str) {
        if let Some((file, started)) = &mut self.board_log {
            let _ = writeln!(file, "{:9.3} {text}", started.elapsed().as_secs_f32());
        }
    }

    fn apply_event(&mut self, event: ReaderEvent) -> Result<()> {
        match event {
            ReaderEvent::Line(index, line) => {
                let board = self.link_boards[index];
                self.log_board_line(&format!("board {}: {line}", board + 1));
                if line.contains("Serial Initialized") {
                    self.handle_reboot(board);
                    return Ok(());
                }
                if matches!(self.board_states[board], BoardState::Rebooting { .. }) && line.starts_with("Drivers OK:") {
                    self.finish_reboot(board);
                    return Ok(());
                }
                // A garbled line can't be acted on. If it was a move's report, the move times out.
                let finished = match apply_line(board, &line, &mut self.in_flight) {
                    Ok(finished) => finished,
                    Err(error) => {
                        self.report_board(&format!("Ignoring a message from motor board {}: {error}", board + 1));
                        None
                    }
                };
                if let Some((motor, outcome, microsteps)) = finished {
                    let flight = self.in_flight.remove(&motor).expect("apply_line only finishes moves in flight");
                    if flight.keep_slot {
                        self.held_slots.insert(motor, Instant::now() + SLOT_HOLD);
                    }
                    self.finish_move(flight.batch, flight.request, MoveResult { motor, outcome, microsteps });
                }
                Ok(())
            }
            ReaderEvent::Closed(index) => {
                self.lose_board(self.link_boards[index], "the connection was lost");
                Ok(())
            }
        }
    }

    fn handle_cancel(&mut self) {
        if !self.cancel.load(Ordering::SeqCst) {
            return;
        }
        let nothing_to_cancel = self.queues.iter().all(VecDeque::is_empty)
            && self.in_flight.values().all(|flight| flight.stopping);
        if nothing_to_cancel {
            return;
        }
        self.stop_all();
        let waiting: Vec<QueuedMove> = self.queues.iter_mut().flat_map(|queue| queue.drain(..)).collect();
        for queued in waiting {
            let motor = queued.requested.motor;
            self.finish_move(queued.batch, queued.request, MoveResult { motor, outcome: MoveOutcome::NotStarted, microsteps: Some(0) });
        }
        let deadline = Instant::now() + self.stop_timeout;
        for flight in self.in_flight.values_mut() {
            flight.stopping = true;
            flight.deadline = deadline;
        }
    }

    // Stops the moves of motors asked to stop on their own, leaving the others running. A
    // waiting move ends here, and a running one ends when its board reports the stop.
    fn handle_motor_stops(&mut self) -> Result<()> {
        let mut stopped = Vec::new();
        for queue in self.queues.iter_mut() {
            let motor_stops = &self.motor_stops;
            queue.retain(|queued| {
                let stop = motor_stops[queued.requested.motor].load(Ordering::SeqCst);
                if stop {
                    stopped.push((queued.batch, queued.request, queued.requested.motor));
                }
                !stop
            });
        }
        for (batch, request, motor) in stopped {
            self.finish_move(batch, request, MoveResult { motor, outcome: MoveOutcome::NotStarted, microsteps: Some(0) });
        }
        let mut to_stop = Vec::new();
        for (motor, flight) in self.in_flight.iter_mut() {
            if flight.stopping || !self.motor_stops[*motor].load(Ordering::SeqCst) {
                continue;
            }
            flight.stopping = true;
            flight.deadline = Instant::now() + self.stop_timeout;
            to_stop.push(*motor);
        }
        for motor in to_stop {
            let (board, channel) = board_and_channel(motor);
            self.send_or_lose(board, channel, "STOP", 1);
        }
        Ok(())
    }

    // The boards take turns, so that the load is shared between their power supplies
    fn start_waiting_moves(&mut self) -> Result<()> {
        let first_board = self.next_start_board;
        for offset in 0..NUM_BOARDS {
            let board = (first_board + offset) % NUM_BOARDS;
            match self.board_states[board] {
                BoardState::Ready => {}
                BoardState::Rebooting { .. } => continue,
                BoardState::Lost => {
                    self.refuse_waiting_moves(board);
                    continue;
                }
            }
            loop {
                let now = Instant::now();
                self.held_slots.retain(|_, until| *until > now);
                let moving = self.in_flight.keys().chain(self.held_slots.keys())
                    .filter(|m| board_and_channel(**m).0 == board)
                    .count();
                if moving >= self.max_moving_per_board {
                    break;
                }
                if self.last_start[board].is_some_and(|time| time.elapsed() < self.min_start_gap) {
                    break;
                }
                let Some(next) = self.queues[board].front() else {
                    break;
                };
                if next.requested.spaced && self.last_spaced_start.is_some_and(|time| time.elapsed() < self.long_move_start_gap) {
                    break;
                }
                let queued = self.queues[board].pop_front().expect("just looked at it");
                let requested = queued.requested;
                let (_, channel) = board_and_channel(requested.motor);
                let sent = self.send_or_lose(board, channel, if requested.stallguard { "ALLOW_SG" } else { "INHIBIT_SG" }, 1)
                    && self.send_or_lose(board, channel, "DIR", if requested.direction == Direction::Cw { 1 } else { 0 })
                    && self.send_or_lose(board, channel, "STEPS", requested.full_steps as i64);
                if !sent {
                    // The STEPS command may have got through before the write failed
                    self.finish_move(queued.batch, queued.request, MoveResult {
                        motor: requested.motor,
                        outcome: MoveOutcome::Unconfirmed,
                        microsteps: None,
                    });
                    break;
                }
                self.last_start[board] = Some(Instant::now());
                // Only long moves take turns: a motor's shorter ones in between don't use up its board's
                if requested.spaced {
                    self.last_spaced_start = self.last_start[board];
                    self.next_start_board = (board + 1) % NUM_BOARDS;
                }
                self.log_board_line(&format!(
                    "start motor {} {:?} {} steps, StallGuard {}",
                    requested.motor,
                    requested.direction,
                    requested.full_steps,
                    if requested.stallguard { "on" } else { "off" }
                ));

                let expected = expected_move_secs(requested.full_steps, self.speed, self.acceleration);
                let timeout = Duration::from_secs_f32(2.0 * expected) + self.move_timeout_margin;
                self.in_flight.insert(requested.motor, InFlight {
                    batch: queued.batch,
                    request: queued.request,
                    keep_slot: requested.keep_slot,
                    deadline: Instant::now() + timeout,
                    stalled: false,
                    stopping: false,
                });
            }
        }
        Ok(())
    }

    // Stops moves that have overrun and gives up on ones that never answered the stop.
    fn handle_deadlines(&mut self) -> Result<()> {
        let now = Instant::now();
        let overdue: Vec<usize> = self.in_flight
            .iter()
            .filter(|(_, flight)| now >= flight.deadline)
            .map(|(motor, _)| *motor)
            .collect();
        for motor in overdue {
            let (board, channel) = board_and_channel(motor);
            // Losing a board for an earlier motor in this list also ends this one's move
            let Some(flight) = self.in_flight.get_mut(&motor) else {
                continue;
            };
            if flight.stopping {
                let flight = self.in_flight.remove(&motor).expect("listed from in_flight above");
                self.finish_move(flight.batch, flight.request, MoveResult {
                    motor,
                    outcome: MoveOutcome::Unconfirmed,
                    microsteps: None,
                });
            } else {
                flight.stopping = true;
                flight.deadline = now + self.stop_timeout;
                self.send_or_lose(board, channel, "STOP", 1);
            }
        }
        Ok(())
    }

    /// A flag that cancels moves when set: see `run_moves`.
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// One flag per motor. Setting one stops only that motor's moves, and its further moves
    /// don't start until the flag is cleared.
    pub fn motor_stop_handle(&self) -> Arc<[AtomicBool; NUM_BOARDS * MOTORS_PER_BOARD]> {
        self.motor_stops.clone()
    }

    /// Uses an existing flag as the cancel flag, so one stop request can reach everything.
    pub fn set_cancel_handle(&mut self, cancel: Arc<AtomicBool>) {
        self.cancel = cancel;
    }

    /// Changes the speed of all motors, in full steps per second.
    pub fn set_speed(&mut self, speed: u32) -> Result<()> {
        ensure!(speed > 0, "speed must be above 0");
        // A board that's rebooting gets the new speed along with its other settings
        self.speed = speed;
        for board in 0..NUM_BOARDS {
            if self.boards[board].is_some() && self.board_states[board] == BoardState::Ready {
                self.send_or_lose(board, 0, "SPEED", speed as i64);
            }
        }
        Ok(())
    }

    /// Everything the boards say for this long, for diagnosing a problem by eye.
    pub fn listen(&mut self, duration: Duration) -> Result<Vec<String>> {
        let deadline = Instant::now() + duration;
        let mut lines = Vec::new();
        while Instant::now() < deadline && !self.cancel.load(Ordering::SeqCst) {
            match self.lines_rx.recv_timeout(POLL_INTERVAL) {
                Ok(ReaderEvent::Line(index, line)) => lines.push(format!("board {}: {line}", self.link_boards[index] + 1)),
                Ok(ReaderEvent::Closed(index)) => self.lose_board(self.link_boards[index], "the connection was lost"),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(lines)
    }

    /// Asks every motor to stop. Best effort: used when something has already gone wrong.
    pub fn stop_all(&mut self) {
        for board in self.boards.iter_mut().flatten() {
            let _ = board.send(0, "STOP", 1);
        }
    }
}

impl Drop for MotorController {
    fn drop(&mut self) {
        self.stop_all();
        self.stop_readers.store(true, Ordering::SeqCst);
        for reader in self.readers.drain(..) {
            let _ = reader.join();
        }
    }
}

impl MoveRunner for MotorController {
    fn run_moves(&mut self, moves: &[MotorMove]) -> Result<Vec<MoveResult>> {
        MotorController::run_moves(self, moves)
    }

    fn start_move(&mut self, requested: MotorMove) -> Result<u64> {
        self.submit(&[requested])
    }

    fn finished_moves(&mut self) -> Result<Vec<(u64, MoveResult)>> {
        if let Err(error) = self.pump(POLL_INTERVAL) {
            self.abandon_moves();
            return Err(error);
        }
        let done: Vec<u64> = self.batches.iter().filter(|(_, batch)| batch.remaining == 0).map(|(id, _)| *id).collect();
        Ok(done.into_iter().filter_map(|id| Some((id, self.take_finished(id)?[0]))).collect())
    }

    fn set_speed(&mut self, speed: u32) -> Result<()> {
        MotorController::set_speed(self, speed)
    }

    fn listen(&mut self, duration: Duration) -> Result<Vec<String>> {
        MotorController::listen(self, duration)
    }

    fn stop_all(&mut self) {
        MotorController::stop_all(self)
    }
}

type Reply<T> = Sender<Result<T, String>>;

enum ServiceRequest {
    Run(Vec<MotorMove>, Reply<Vec<MoveResult>>),
    SetSpeed(u32, Reply<()>),
    Listen(Duration, Reply<Vec<String>>),
    StopAll,
    Shutdown,
}

/// Owns a `MotorController` on its own thread, so that any number of `MotorClient`s can have
/// moves running at once. All of them share one schedule, so the limits on each board's
/// power supply hold across everything that's running. Dropping it stops the motors.
pub struct MotorService {
    requests: Sender<ServiceRequest>,
    thread: Option<JoinHandle<()>>,
}

impl MotorService {
    pub fn start(mut controller: MotorController) -> Self {
        let (requests, incoming) = channel();
        let thread = std::thread::spawn(move || {
            let mut waiting: Vec<(u64, Reply<Vec<MoveResult>>)> = Vec::new();
            let mut failed: Option<String> = None;
            loop {
                let idle = waiting.is_empty();
                let wait = if idle { POLL_INTERVAL } else { Duration::ZERO };
                let mut next = incoming.recv_timeout(wait).ok();
                while let Some(request) = next {
                    match request {
                        ServiceRequest::Run(moves, reply) => {
                            if let Some(message) = &failed {
                                let _ = reply.send(Err(message.clone()));
                            } else {
                                match controller.submit(&moves) {
                                    Ok(batch) => waiting.push((batch, reply)),
                                    Err(error) => {
                                        let _ = reply.send(Err(format!("{error:#}")));
                                    }
                                }
                            }
                        }
                        ServiceRequest::SetSpeed(speed, reply) => {
                            let _ = reply.send(controller.set_speed(speed).map_err(|error| format!("{error:#}")));
                        }
                        ServiceRequest::Listen(duration, reply) => {
                            let _ = reply.send(controller.listen(duration).map_err(|error| format!("{error:#}")));
                        }
                        ServiceRequest::StopAll => controller.stop_all(),
                        ServiceRequest::Shutdown => return,
                    }
                    next = incoming.try_recv().ok();
                }

                if failed.is_none() {
                    let wait = if idle { Duration::ZERO } else { POLL_INTERVAL };
                    if let Err(error) = controller.pump(wait) {
                        let message = format!("{error:#}");
                        controller.abandon_moves();
                        for (_, reply) in waiting.drain(..) {
                            let _ = reply.send(Err(message.clone()));
                        }
                        failed = Some(message);
                    }
                }
                waiting.retain(|(batch, reply)| match controller.take_finished(*batch) {
                    Some(results) => {
                        let _ = reply.send(Ok(results));
                        false
                    }
                    None => true,
                });
            }
        });
        Self { requests, thread: Some(thread) }
    }

    pub fn client(&self) -> MotorClient {
        MotorClient { requests: self.requests.clone(), pending: HashMap::new(), next_ticket: 0 }
    }
}

impl Drop for MotorService {
    fn drop(&mut self) {
        let _ = self.requests.send(ServiceRequest::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One user of a `MotorService`. Each call waits for its own moves only.
pub struct MotorClient {
    requests: Sender<ServiceRequest>,
    pending: HashMap<u64, Receiver<Result<Vec<MoveResult>, String>>>,
    next_ticket: u64,
}

impl Clone for MotorClient {
    // A copy starts with no moves of its own
    fn clone(&self) -> Self {
        Self { requests: self.requests.clone(), pending: HashMap::new(), next_ticket: 0 }
    }
}

impl MotorClient {
    fn ask<T>(&self, request: impl FnOnce(Reply<T>) -> ServiceRequest) -> Result<T> {
        let (reply, answer) = channel();
        self.requests.send(request(reply)).map_err(|_| anyhow!("the motor service has stopped"))?;
        answer
            .recv()
            .map_err(|_| anyhow!("the motor service has stopped"))?
            .map_err(|message| anyhow!(message))
    }
}

impl MoveRunner for MotorClient {
    fn run_moves(&mut self, moves: &[MotorMove]) -> Result<Vec<MoveResult>> {
        self.ask(|reply| ServiceRequest::Run(moves.to_vec(), reply))
    }

    fn start_move(&mut self, requested: MotorMove) -> Result<u64> {
        let (reply, answer) = channel();
        self.requests
            .send(ServiceRequest::Run(vec![requested], reply))
            .map_err(|_| anyhow!("the motor service has stopped"))?;
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.pending.insert(ticket, answer);
        Ok(ticket)
    }

    fn finished_moves(&mut self) -> Result<Vec<(u64, MoveResult)>> {
        let mut finished = Vec::new();
        for (ticket, answer) in &self.pending {
            match answer.try_recv() {
                Ok(Ok(results)) => finished.push((*ticket, results[0])),
                Ok(Err(message)) => bail!(message),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => bail!("the motor service has stopped"),
            }
        }
        for (ticket, _) in &finished {
            self.pending.remove(ticket);
        }
        if finished.is_empty() {
            std::thread::sleep(POLL_INTERVAL);
        }
        Ok(finished)
    }

    fn set_speed(&mut self, speed: u32) -> Result<()> {
        self.ask(|reply| ServiceRequest::SetSpeed(speed, reply))
    }

    fn listen(&mut self, duration: Duration) -> Result<Vec<String>> {
        self.ask(|reply| ServiceRequest::Listen(duration, reply))
    }

    fn stop_all(&mut self) {
        let _ = self.requests.send(ServiceRequest::StopAll);
    }
}

fn spawn_reader(
    index: usize,
    mut reader: Box<dyn Read + Send>,
    lines_tx: Sender<ReaderEvent>,
    stop: Arc<AtomicBool>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buffer = [0_u8; 256];
        let mut line = Vec::new();
        while !stop.load(Ordering::SeqCst) {
            match reader.read(&mut buffer) {
                Ok(0) => {
                    let _ = lines_tx.send(ReaderEvent::Closed(index));
                    return;
                }
                Ok(count) => {
                    for byte in &buffer[..count] {
                        if *byte == b'\n' {
                            // Boot ROM output arrives at another baud rate and looks like noise
                            let text = String::from_utf8_lossy(&line).trim().to_string();
                            line.clear();
                            if !text.is_empty() && lines_tx.send(ReaderEvent::Line(index, text)).is_err() {
                                return;
                            }
                        } else {
                            line.push(*byte);
                        }
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
                Err(_) => {
                    let _ = lines_tx.send(ReaderEvent::Closed(index));
                    return;
                }
            }
        }
    })
}

// Waits until each board has finished booting and said who it is, asking repeatedly because
// a board may or may not have reset when its port was opened. BOARD_ID coming after
// Drivers OK only happens in answer to WHOAMI, once setup() has finished.
fn wait_for_boards(
    writers: &mut [Option<BoardWriter>],
    lines_rx: &Receiver<ReaderEvent>,
    timeout: Duration,
) -> Result<Vec<BoardInfo>> {
    let deadline = Instant::now() + timeout;
    let mut drivers: Vec<Option<Vec<usize>>> = vec![None; writers.len()];
    let mut infos: Vec<Option<BoardInfo>> = (0..writers.len()).map(|_| None).collect();
    let mut last_asked: Option<Instant> = None;

    while infos.iter().any(|info| info.is_none()) {
        if last_asked.is_none_or(|time| time.elapsed() >= WHOAMI_INTERVAL) {
            for (index, writer) in writers.iter_mut().enumerate() {
                if infos[index].is_none() {
                    writer.as_mut().expect("writers are still in place").send(0, "WHOAMI", 1)?;
                }
            }
            last_asked = Some(Instant::now());
        }
        if Instant::now() >= deadline {
            let missing: Vec<&str> = writers
                .iter()
                .zip(&infos)
                .filter(|(_, info)| info.is_none())
                .map(|(writer, _)| writer.as_ref().expect("writers are still in place").port_name.as_str())
                .collect();
            bail!(
                "no answer from the motor board(s) on {missing:?} after {:.0} s. Check that they're \
                 powered and flashed with the firmware from dal2/ESP32",
                timeout.as_secs_f32()
            );
        }
        match lines_rx.recv_timeout(POLL_INTERVAL) {
            Ok(ReaderEvent::Line(index, line)) => {
                if let Some(list) = line.strip_prefix("Drivers OK:") {
                    drivers[index] = Some(list.split_whitespace().filter_map(|d| d.parse().ok()).collect());
                } else if let Some(id) = line.strip_prefix("BOARD_ID:") {
                    if let (Some(list), Ok(id)) = (drivers[index].clone(), id.trim().parse()) {
                        infos[index] = Some(BoardInfo { id, drivers: list });
                    }
                }
            }
            Ok(ReaderEvent::Closed(index)) => bail!("lost the connection to motor board link {index}"),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => bail!("lost the connection to the motor boards"),
        }
    }
    Ok(infos.into_iter().map(|info| info.expect("the loop waits for all of them")).collect())
}

fn send_settings(board: &mut BoardWriter, config: &MotorConfig, speed: u32) -> Result<()> {
    board.send(0, "SPEED", speed as i64)?;
    board.send(0, "ACCEL", config.acceleration as i64)?;
    board.send(0, "CURRENT", config.current_ma as i64)?;
    board.send(0, "SG", config.stallguard_threshold as i64)?;
    board.send(0, "SG_WARNINGS", config.stallguard_warnings as i64)?;
    board.send(0, "IDLEPD", config.idle_powerdown as i64)?;
    board.send(0, "ALLOW_SG", 1)
}

// Reads one line from a board. Returns the motor, outcome and steps if this ended a move.
// The firmware also prints a lot of status text, which is ignored here.
fn apply_line(
    board: usize,
    line: &str,
    in_flight: &mut HashMap<usize, InFlight>,
) -> Result<Option<(usize, MoveOutcome, Option<i64>)>> {
    if let Some(report) = line.strip_prefix("MOTOR_COMPLETE:") {
        let (channel, microsteps) = parse_report(report, line)?;
        return Ok(finished_move(board, channel, in_flight, |flight| {
            (if flight.stalled { MoveOutcome::Stalled } else { MoveOutcome::Completed }, Some(microsteps))
        }));
    }
    if let Some(report) = line.strip_prefix("MOTOR_STOPPED:") {
        let (channel, microsteps) = parse_report(report, line)?;
        return Ok(finished_move(board, channel, in_flight, |_| (MoveOutcome::TimedOut, Some(microsteps))));
    }
    if let Some(rest) = line.strip_prefix("!!! Motor ") {
        let channel: usize = rest
            .split_whitespace()
            .next()
            .and_then(|word| word.parse().ok())
            .ok_or_else(|| anyhow!("unreadable motor number in board message: {line}"))?;
        if rest.contains("STALL DETECTED") {
            // MOTOR_COMPLETE follows with the step count
            if let Some(flight) = motor_from(board, channel).and_then(|motor| in_flight.get_mut(&motor)) {
                flight.stalled = true;
            }
        } else if rest.contains("movement refused") {
            return Ok(finished_move(board, channel, in_flight, |_| (MoveOutcome::Refused, Some(0))));
        }
    }
    Ok(None)
}

fn parse_report(report: &str, line: &str) -> Result<(usize, i64)> {
    let (channel, microsteps) = report
        .split_once(':')
        .ok_or_else(|| anyhow!("board message has no step count, so its firmware is too old: {line}"))?;
    let channel = channel.trim().parse().with_context(|| format!("unreadable board message: {line}"))?;
    let microsteps = microsteps.trim().parse().with_context(|| format!("unreadable board message: {line}"))?;
    Ok((channel, microsteps))
}

fn finished_move(
    board: usize,
    channel: usize,
    in_flight: &HashMap<usize, InFlight>,
    outcome: impl Fn(&InFlight) -> (MoveOutcome, Option<i64>),
) -> Option<(usize, MoveOutcome, Option<i64>)> {
    let motor = motor_from(board, channel)?;
    let flight = in_flight.get(&motor)?;
    let (outcome, microsteps) = outcome(flight);
    Some((motor, outcome, microsteps))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::Config;
    use std::sync::Mutex;
    use std::sync::mpsc::RecvTimeoutError;

    /// How a simulated motor responds to STEPS.
    #[derive(Clone, Copy, PartialEq)]
    enum SimMove {
        Complete,
        Stall,
        /// Says nothing until it's told to stop, then reports
        NeedsStop,
        /// Says nothing at all
        Silent,
        Refuse,
        Reboot,
        /// Completes normally, then repeats the report with a wrong count shortly afterwards
        CompleteThenStaleCopy,
        /// Completes, but its report arrives garbled, as when the serial link spoils a USB packet
        ReportLost,
        /// The first move completes, every later one says nothing
        FirstCompletesThenSilent,
    }

    /// One byte stream, standing in for a serial wire.
    pub(crate) fn pipe() -> (PipeWriter, PipeReader) {
        let (tx, rx) = channel();
        (PipeWriter(tx), PipeReader(rx))
    }

    pub(crate) struct PipeWriter(Sender<Vec<u8>>);
    pub(crate) struct PipeReader(Receiver<Vec<u8>>);

    impl Write for PipeWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.send(bytes.to_vec()).map_err(|_| ErrorKind::BrokenPipe)?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Read for PipeReader {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            match self.0.recv_timeout(Duration::from_millis(5)) {
                // The tests only send short lines, so one read always fits
                Ok(bytes) => {
                    buffer[..bytes.len()].copy_from_slice(&bytes);
                    Ok(bytes.len())
                }
                Err(RecvTimeoutError::Timeout) => Err(ErrorKind::TimedOut.into()),
                Err(RecvTimeoutError::Disconnected) => Ok(0),
            }
        }
    }

    #[derive(Clone)]
    struct SimSpec {
        id: u8,
        drivers: &'static str,
        boots_on_connect: bool,
        answers_whoami: bool,
        moves: HashMap<usize, SimMove>,
        move_ms: u64,
        /// Firmware from 2026-11-09 on: a STOP for a motor whose move already ended and was
        /// reported repeats that report, in case it was lost
        repeats_report_on_stop: bool,
    }

    impl SimSpec {
        fn new(id: u8) -> Self {
            Self {
                id,
                drivers: "1 2 3 4 ",
                boots_on_connect: true,
                answers_whoami: true,
                moves: HashMap::new(),
                move_ms: 10,
                repeats_report_on_stop: true,
            }
        }
    }

    /// What a simulated board saw.
    #[derive(Default)]
    struct SimLog {
        commands: Vec<String>,
        peak_moving: usize,
        move_starts: Vec<Instant>,
    }

    // Follows the firmware's serial behaviour: same commands, same replies, plus status noise.
    fn spawn_board(
        spec: SimSpec,
        mut host_rx: impl Read + Send + 'static,
        mut host_tx: impl Write + Send + 'static,
    ) -> Arc<Mutex<SimLog>> {
        let log = Arc::new(Mutex::new(SimLog::default()));
        let shared = log.clone();
        std::thread::spawn(move || {
            let mut say = move |text: &str| {
                let _ = host_tx.write_all(format!("{text}\n").as_bytes());
            };
            if spec.boots_on_connect {
                say("\u{fffd}\u{fffd}ets boot noise");
                say("Serial Initialized");
                say(&format!("BOARD_ID:{}", spec.id));
                say("Motor 1 initialized. Address: 0b0, STEP Pin: 12, DIR Pin: 14");
                say(&format!("Drivers OK: {}", spec.drivers));
                say("Ready for commands");
            }
            let mut directions = [1_i64; MOTORS_PER_BOARD + 1];
            let mut due: Vec<(Instant, String)> = Vec::new();
            let mut waiting_for_stop: HashMap<usize, i64> = HashMap::new();
            // Each motor's last report, while it hasn't moved since: what a STOP repeats
            let mut last_report: HashMap<usize, String> = HashMap::new();
            let mut moves_started: HashMap<usize, usize> = HashMap::new();
            let mut buffer = [0_u8; 256];
            let mut line = Vec::new();
            loop {
                let now = Instant::now();
                due.retain(|(time, message)| {
                    if *time <= now {
                        say("Motor 1 SG: 200 (CONST-ON)");
                        if let Some(lost) = message.strip_prefix("LOST ") {
                            // 64 bytes spoiled, as seen on the real boards
                            let channel = lost.split(':').nth(1).unwrap();
                            say(&format!("{}Motor {channel} stopped - IDLE (StallGuard ready)", "\u{fffd}".repeat(64)));
                            last_report.insert(channel.parse().unwrap(), lost.to_string());
                        } else {
                            say(message);
                            if let Some(report) = message.strip_prefix("MOTOR_COMPLETE:") {
                                last_report.insert(report.split(':').next().unwrap().parse().unwrap(), message.clone());
                            }
                        }
                        false
                    } else {
                        true
                    }
                });
                match host_rx.read(&mut buffer) {
                    Ok(0) => return,
                    Ok(count) => line.extend_from_slice(&buffer[..count]),
                    Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {}
                    Err(_) => return,
                }
                while let Some(end) = line.iter().position(|b| *b == b'\n') {
                    let text = String::from_utf8_lossy(&line[..end]).to_string();
                    line.drain(..=end);
                    shared.lock().unwrap().commands.push(text.clone());
                    let (motor, command) = text.split_once(' ').unwrap();
                    let channel: usize = motor.strip_prefix("MOTOR:").unwrap().parse().unwrap();
                    let (name, value) = command.split_once(':').unwrap();
                    let value: i64 = value.parse().unwrap();
                    match name {
                        "WHOAMI" if spec.answers_whoami => {
                            say(&format!("Drivers OK: {}", spec.drivers));
                            say(&format!("BOARD_ID:{}", spec.id));
                        }
                        "DIR" => directions[channel] = value,
                        "STOP" => {
                            // Motor 0 means every motor on the board
                            let stopping: Vec<usize> = waiting_for_stop.keys()
                                .copied()
                                .filter(|motor| channel == 0 || *motor == channel)
                                .collect();
                            for motor in &stopping {
                                let steps = waiting_for_stop.remove(motor).unwrap();
                                say(&format!("MOTOR_STOPPED:{motor}:{steps}"));
                            }
                            if channel != 0 && stopping.is_empty() && spec.repeats_report_on_stop {
                                if let Some(report) = last_report.get(&channel) {
                                    say(report);
                                }
                            }
                        }
                        "STEPS" => {
                            let sign = if directions[channel] == 1 { 1 } else { -1 };
                            let full = sign * value * MICROSTEPS_PER_FULL_STEP;
                            let at = now + Duration::from_millis(spec.move_ms);
                            // A new move: there's no earlier report to repeat until it ends
                            last_report.remove(&channel);
                            let earlier_moves = *moves_started.entry(channel).and_modify(|count| *count += 1).or_insert(1) - 1;
                            match spec.moves.get(&channel).copied().unwrap_or(SimMove::Complete) {
                                SimMove::Complete => due.push((at, format!("MOTOR_COMPLETE:{channel}:{full}"))),
                                SimMove::Stall => {
                                    say(&format!("!!! Motor {channel} STALL DETECTED (SG: 12) - Emergency stop"));
                                    let report = format!("MOTOR_COMPLETE:{channel}:{}", full / 2);
                                    say(&report);
                                    last_report.insert(channel, report);
                                }
                                SimMove::ReportLost => due.push((at, format!("LOST MOTOR_COMPLETE:{channel}:{full}"))),
                                SimMove::FirstCompletesThenSilent if earlier_moves == 0 => {
                                    due.push((at, format!("MOTOR_COMPLETE:{channel}:{full}")));
                                }
                                SimMove::FirstCompletesThenSilent => {}
                                SimMove::NeedsStop => {
                                    waiting_for_stop.insert(channel, full / 4);
                                }
                                SimMove::Silent => {}
                                SimMove::Refuse => {
                                    say(&format!("!!! Motor {channel} DRIVER NOT DETECTED - movement refused (no StallGuard protection)"));
                                }
                                SimMove::Reboot => say("Serial Initialized"),
                                SimMove::CompleteThenStaleCopy => {
                                    due.push((at, format!("MOTOR_COMPLETE:{channel}:{full}")));
                                    due.push((at + Duration::from_millis(15), format!("MOTOR_COMPLETE:{channel}:999")));
                                }
                            }
                            let mut log = shared.lock().unwrap();
                            log.move_starts.push(now);
                            let moving = due.len() + waiting_for_stop.len();
                            log.peak_moving = log.peak_moving.max(moving);
                        }
                        _ => {}
                    }
                }
            }
        });
        log
    }

    fn test_config() -> MotorConfig {
        let mut config = Config::default().motors;
        config.boot_timeout_secs = 1.0;
        config.move_timeout_margin_secs = 0.0;
        config.stop_timeout_secs = 0.1;
        config.min_start_gap_secs = 0.0;
        config.long_move_start_gap_secs = 0.0;
        config
    }

    // Connects to simulated boards, in the order given.
    fn connect_with(specs: Vec<SimSpec>, config: &MotorConfig, num_motors: usize) -> (Result<MotorController>, Vec<Arc<Mutex<SimLog>>>) {
        let mut links = Vec::new();
        let mut logs = Vec::new();
        for (i, spec) in specs.into_iter().enumerate() {
            let (to_board, from_host) = pipe();
            let (to_host, from_board) = pipe();
            logs.push(spawn_board(spec, from_host, to_host));
            links.push(BoardLink {
                port_name: format!("sim{i}"),
                reader: Box::new(from_board),
                writer: Box::new(to_board),
            });
        }
        (MotorController::from_links(links, config, num_motors), logs)
    }

    fn step(motor: usize, direction: Direction, full_steps: u32) -> MotorMove {
        MotorMove { motor, direction, full_steps, stallguard: true, spaced: false, keep_slot: false }
    }

    fn commands(log: &Arc<Mutex<SimLog>>) -> Vec<String> {
        log.lock().unwrap().commands.clone()
    }

    #[test]
    fn strings_map_to_boards_and_one_based_motors() {
        let expected = [(0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (1, 4)];
        for (motor, (board, channel)) in expected.into_iter().enumerate() {
            assert_eq!(board_and_channel(motor), (board, channel));
            assert_eq!(motor_from(board, channel), Some(motor));
        }
        // Motor 0 on the wire means every motor on the board, so no string may use it
        assert!((0..8).all(|motor| board_and_channel(motor).1 != 0));
        assert_eq!(motor_from(0, 0), None);
        assert_eq!(motor_from(0, 5), None);
    }

    #[test]
    fn expected_move_time_follows_the_ramp() {
        // 50 steps up to speed and 50 back down, 0.5 s each
        assert!((expected_move_secs(100, 200, 400) - 1.0).abs() < 1e-5);
        assert!((expected_move_secs(300, 200, 400) - 2.0).abs() < 1e-5);
        assert!((expected_move_secs(25, 200, 400) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn boards_are_placed_by_id_whatever_the_port_order() {
        // Board 2 on the first port, board 1 on the second
        let (controller, logs) = connect_with(vec![SimSpec::new(2), SimSpec::new(1)], &test_config(), 8);
        let mut controller = controller.unwrap();
        let results = controller.run_moves(&[step(0, Direction::Cw, 10), step(1, Direction::Ccw, 20)]).unwrap();

        assert!(commands(&logs[1]).contains(&"MOTOR:1 STEPS:10".to_string()), "string 0 belongs to board 1");
        assert!(commands(&logs[0]).contains(&"MOTOR:1 STEPS:20".to_string()), "string 1 belongs to board 2");
        assert_eq!(results[0], MoveResult { motor: 0, outcome: MoveOutcome::Completed, microsteps: Some(2560) });
        assert_eq!(results[1], MoveResult { motor: 1, outcome: MoveOutcome::Completed, microsteps: Some(-5120) });
    }

    #[test]
    fn connects_to_a_board_that_did_not_reset() {
        let mut quiet = SimSpec::new(1);
        quiet.boots_on_connect = false;
        let (controller, _logs) = connect_with(vec![quiet, SimSpec::new(2)], &test_config(), 8);
        assert!(controller.is_ok());
    }

    #[test]
    fn settings_go_to_both_boards() {
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        // A move's commands arrive after the settings, so this also waits for them
        controller.run_moves(&[step(0, Direction::Cw, 1), step(1, Direction::Cw, 1)]).unwrap();
        for log in &logs {
            let seen = commands(log);
            for wanted in ["MOTOR:0 SPEED:200", "MOTOR:0 ACCEL:400", "MOTOR:0 CURRENT:1200", "MOTOR:0 SG:150", "MOTOR:0 SG_WARNINGS:5", "MOTOR:0 IDLEPD:1", "MOTOR:0 ALLOW_SG:1"] {
                assert!(seen.contains(&wanted.to_string()), "missing {wanted}");
            }
        }
    }

    #[test]
    fn connecting_refuses_bad_boards() {
        let error = |specs, motors| {
            let (controller, _logs) = connect_with(specs, &test_config(), motors);
            controller.err().expect("should have refused").to_string()
        };
        assert!(error(vec![SimSpec::new(0), SimSpec::new(2)], 8).contains("no board ID"));
        assert!(error(vec![SimSpec::new(1), SimSpec::new(1)], 8).contains("two motor boards"));
        assert!(error(vec![SimSpec::new(1)], 8).contains("isn't connected"));

        let mut broken = SimSpec::new(2);
        broken.drivers = "1 3 4 ";
        assert!(error(vec![SimSpec::new(1), broken], 8).contains("no working driver"));

        let mut old_firmware = SimSpec::new(1);
        old_firmware.answers_whoami = false;
        assert!(error(vec![old_firmware], 1).contains("no answer"));
    }

    #[test]
    fn a_missing_driver_only_matters_if_it_is_in_use() {
        // String 7 is board 2's motor 4, which only 8 strings need
        let mut partial = SimSpec::new(2);
        partial.drivers = "1 2 3 ";
        let (controller, _logs) = connect_with(vec![SimSpec::new(1), partial], &test_config(), 7);
        assert!(controller.is_ok());
    }

    #[test]
    fn one_board_is_enough_for_one_string() {
        let (controller, _logs) = connect_with(vec![SimSpec::new(1)], &test_config(), 1);
        assert!(controller.unwrap().run_moves(&[step(0, Direction::Cw, 5)]).is_ok());
    }

    #[test]
    fn move_commands_are_correct_and_ordered() {
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        let moves = [
            MotorMove { motor: 2, direction: Direction::Ccw, full_steps: 30, stallguard: false, spaced: false, keep_slot: false },
            MotorMove { motor: 4, direction: Direction::Cw, full_steps: 40, stallguard: true, spaced: false, keep_slot: false },
        ];
        controller.run_moves(&moves).unwrap();
        let seen = commands(&logs[0]);
        let position = |wanted: &str| seen.iter().position(|c| c == wanted).unwrap_or_else(|| panic!("missing {wanted}"));
        assert!(position("MOTOR:2 INHIBIT_SG:1") < position("MOTOR:2 DIR:0"));
        assert!(position("MOTOR:2 DIR:0") < position("MOTOR:2 STEPS:30"));
        assert!(position("MOTOR:3 ALLOW_SG:1") < position("MOTOR:3 DIR:1"));
        assert!(position("MOTOR:3 DIR:1") < position("MOTOR:3 STEPS:40"));
    }

    #[test]
    fn every_outcome_is_reported_in_request_order() {
        let mut board_1 = SimSpec::new(1);
        board_1.moves.insert(1, SimMove::Stall);
        board_1.moves.insert(2, SimMove::NeedsStop);
        let mut board_2 = SimSpec::new(2);
        board_2.moves.insert(1, SimMove::Silent);
        board_2.moves.insert(2, SimMove::Refuse);
        let (controller, _logs) = connect_with(vec![board_1, board_2], &test_config(), 8);
        let mut controller = controller.unwrap();

        let results = controller.run_moves(&[
            step(3, Direction::Cw, 1),  // board 2 motor 2: refused
            step(1, Direction::Cw, 1),  // board 2 motor 1: silent
            step(2, Direction::Ccw, 4), // board 1 motor 2: needs a stop
            step(0, Direction::Cw, 2),  // board 1 motor 1: stalls
        ]).unwrap();
        assert_eq!(results, vec![
            MoveResult { motor: 3, outcome: MoveOutcome::Refused, microsteps: Some(0) },
            MoveResult { motor: 1, outcome: MoveOutcome::Unconfirmed, microsteps: None },
            MoveResult { motor: 2, outcome: MoveOutcome::TimedOut, microsteps: Some(-256) },
            MoveResult { motor: 0, outcome: MoveOutcome::Stalled, microsteps: Some(256) },
        ]);
    }

    #[test]
    fn a_lost_completion_report_is_asked_for_again_and_the_move_counts() {
        let mut board_1 = SimSpec::new(1);
        board_1.moves.insert(1, SimMove::ReportLost);
        let (controller, logs) = connect_with(vec![board_1, SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        let results = controller.run_moves(&[step(0, Direction::Cw, 100), step(2, Direction::Ccw, 30)]).unwrap();
        // The full move, with its real count, though the first report never arrived readable
        assert_eq!(results[0], MoveResult { motor: 0, outcome: MoveOutcome::Completed, microsteps: Some(100 * MICROSTEPS_PER_FULL_STEP) });
        assert_eq!(results[1].outcome, MoveOutcome::Completed);
        assert!(commands(&logs[0]).iter().any(|c| c == "MOTOR:1 STOP:1"), "it was asked for with a stop");
    }

    #[test]
    fn with_older_firmware_a_lost_report_leaves_the_move_unconfirmed() {
        let mut board_1 = SimSpec::new(1);
        board_1.moves.insert(1, SimMove::ReportLost);
        board_1.repeats_report_on_stop = false;
        let (controller, _logs) = connect_with(vec![board_1, SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        let results = controller.run_moves(&[step(0, Direction::Cw, 100)]).unwrap();
        assert_eq!(results[0], MoveResult { motor: 0, outcome: MoveOutcome::Unconfirmed, microsteps: None });
    }

    #[test]
    fn a_stop_repeats_nothing_once_a_new_move_has_started() {
        // The first move is reported, then the next one never answers: the stop for it mustn't
        // bring back the first move's report, or the second move would get the first one's count
        let mut board_1 = SimSpec::new(1);
        board_1.moves.insert(1, SimMove::FirstCompletesThenSilent);
        let (controller, logs) = connect_with(vec![board_1, SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        let results = controller.run_moves(&[step(0, Direction::Cw, 10)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Completed);
        let results = controller.run_moves(&[step(0, Direction::Cw, 20)]).unwrap();
        assert_eq!(results[0], MoveResult { motor: 0, outcome: MoveOutcome::Unconfirmed, microsteps: None });
        assert!(commands(&logs[0]).iter().any(|c| c == "MOTOR:1 STOP:1"));
    }

    #[test]
    fn a_board_that_reboots_gets_its_settings_back_and_carries_on() {
        let mut board_1 = SimSpec::new(1);
        board_1.moves.insert(1, SimMove::Reboot);
        let (controller, logs) = connect_with(vec![board_1, SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        // Motor 1 is on the other board and isn't affected
        let results = controller.run_moves(&[step(0, Direction::Cw, 100), step(1, Direction::Cw, 10)]).unwrap();
        assert_eq!(results[0], MoveResult { motor: 0, outcome: MoveOutcome::Unconfirmed, microsteps: None });
        assert_eq!(results[1].outcome, MoveOutcome::Completed);

        // Motor 2 is on the rebooted board, and waits until it's ready
        let results = controller.run_moves(&[step(2, Direction::Cw, 10)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Completed);
        let seen = commands(&logs[0]);
        let settings = seen.iter().filter(|c| c.as_str() == "MOTOR:0 ACCEL:400").count();
        assert_eq!(settings, 2, "sent at connection and again after the reboot");
        let resent = seen.iter().rposition(|c| c == "MOTOR:0 ALLOW_SG:1").unwrap();
        let moved = seen.iter().position(|c| c == "MOTOR:2 STEPS:10").unwrap();
        assert!(resent < moved, "settings arrive before the next move");
    }

    #[test]
    fn a_board_that_never_comes_back_is_lost_but_the_other_keeps_working() {
        let (controller, _logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        // Its boot time is already up, so this looks like a board that died during a reboot
        controller.board_states[0] = BoardState::Rebooting { since: Instant::now() - Duration::from_secs(5), last_asked: None };

        let results = controller.run_moves(&[step(2, Direction::Cw, 10), step(1, Direction::Cw, 10)]).unwrap();
        assert_eq!(results[0], MoveResult { motor: 2, outcome: MoveOutcome::Refused, microsteps: Some(0) });
        assert_eq!(results[1].outcome, MoveOutcome::Completed);
    }

    #[test]
    fn a_lost_connection_refuses_that_boards_moves_and_nothing_else() {
        let (controller, _logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        controller.apply_event(ReaderEvent::Closed(0)).unwrap();
        let board = controller.link_boards[0];
        let (on_lost, elsewhere) = if board == 0 { (0, 1) } else { (1, 0) };
        let results = controller.run_moves(&[step(on_lost, Direction::Cw, 10), step(elsewhere, Direction::Cw, 10)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Refused);
        assert_eq!(results[1].outcome, MoveOutcome::Completed);
    }

    #[test]
    fn a_garbled_board_message_is_ignored() {
        let (controller, _logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        controller.apply_event(ReaderEvent::Line(0, "MOTOR_COMPLETE:x:y".to_string())).unwrap();
        controller.apply_event(ReaderEvent::Line(0, "!!! Motor x".to_string())).unwrap();
        let results = controller.run_moves(&[step(0, Direction::Cw, 10)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Completed);
    }

    #[test]
    fn moves_per_board_stay_under_the_limit() {
        let mut config = test_config();
        config.max_moving_per_board = 2;
        let mut slow = SimSpec::new(1);
        slow.move_ms = 30;
        let (controller, logs) = connect_with(vec![slow, SimSpec::new(2)], &config, 8);
        let mut controller = controller.unwrap();
        let results = controller.run_moves(&[
            step(0, Direction::Cw, 100),
            step(2, Direction::Cw, 100),
            step(4, Direction::Cw, 100),
            step(6, Direction::Cw, 100),
        ]).unwrap();
        assert!(results.iter().all(|r| r.outcome == MoveOutcome::Completed));
        assert_eq!(logs[0].lock().unwrap().peak_moving, 2);
    }

    #[test]
    fn starts_on_a_board_are_spaced_out_but_boards_are_independent() {
        let mut config = test_config();
        config.max_moving_per_board = 4;
        config.min_start_gap_secs = 0.1;
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &config, 8);
        let mut controller = controller.unwrap();
        let started = Instant::now();
        let moves = [step(0, Direction::Cw, 100), step(2, Direction::Cw, 100), step(4, Direction::Cw, 100), step(1, Direction::Cw, 100)];
        let results = controller.run_moves(&moves).unwrap();
        assert!(results.iter().all(|r| r.outcome == MoveOutcome::Completed));

        let starts = logs[0].lock().unwrap().move_starts.clone();
        assert_eq!(starts.len(), 3);
        for pair in starts.windows(2) {
            assert!(pair[1] - pair[0] >= Duration::from_millis(90), "starts too close: {:?}", pair[1] - pair[0]);
        }
        // The other board has its own supply, so its move doesn't wait for this one's
        let other = logs[1].lock().unwrap().move_starts[0];
        assert!(other - started < Duration::from_millis(90));

        // The gap also holds from one call to the next
        controller.run_moves(&[step(6, Direction::Cw, 100)]).unwrap();
        let starts = logs[0].lock().unwrap().move_starts.clone();
        assert!(starts[3] - starts[2] >= Duration::from_millis(90));
    }

    #[test]
    fn answers_left_over_from_earlier_moves_are_not_trusted() {
        let mut board = SimSpec::new(1);
        board.moves.insert(1, SimMove::CompleteThenStaleCopy);
        let (controller, _logs) = connect_with(vec![board], &test_config(), 1);
        let mut controller = controller.unwrap();
        let first = controller.run_moves(&[step(0, Direction::Cw, 1)]).unwrap();
        assert_eq!(first[0].microsteps, Some(256));
        // The stale copy arrives while nothing is moving, and has to be gone before the next move
        std::thread::sleep(Duration::from_millis(40));
        let second = controller.run_moves(&[step(0, Direction::Cw, 2)]).unwrap();
        assert_eq!(second[0].microsteps, Some(512));
    }

    #[test]
    fn spaced_moves_wait_for_starts_on_either_board() {
        let mut config = test_config();
        config.long_move_start_gap_secs = 0.1;
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &config, 8);
        let mut controller = controller.unwrap();
        let spaced = |motor| MotorMove { spaced: true, ..step(motor, Direction::Cw, 100) };
        controller.run_moves(&[spaced(0), spaced(1), spaced(2), spaced(3)]).unwrap();
        let board_1 = logs[0].lock().unwrap().move_starts.clone();
        let board_2 = logs[1].lock().unwrap().move_starts.clone();
        // The boards take turns: motors 0, 1, 2, 3, not 0, 2, 1, 3
        assert!(board_1[0] < board_2[0] && board_2[0] < board_1[1] && board_1[1] < board_2[1]);
        let mut starts = board_1;
        starts.extend(board_2);
        starts.sort();
        assert_eq!(starts.len(), 4);
        for pair in starts.windows(2) {
            assert!(pair[1] - pair[0] >= Duration::from_millis(90), "starts too close: {:?}", pair[1] - pair[0]);
        }

        // A shorter move goes ahead of a long one that's still waiting for its turn
        let mut config = test_config();
        config.long_move_start_gap_secs = 10.0;
        let (other, other_logs) = connect_with(vec![SimSpec::new(1)], &config, 1);
        let mut other = other.unwrap();
        other.num_motors = 5;
        other.run_moves(&[spaced(0)]).unwrap();
        let waiting = other.submit(&[spaced(2)]).unwrap();
        let results = other.run_moves(&[step(4, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Completed);
        assert!(other.take_finished(waiting).is_none(), "the long move is still waiting");
        assert!(!commands(&other_logs[0]).contains(&"MOTOR:2 STEPS:100".to_string()));
        other.motor_stops[2].store(true, Ordering::SeqCst);
        other.pump(Duration::ZERO).unwrap();

        // Ordinary moves don't wait for it, as training's steps have to start together
        let before = Instant::now();
        controller.run_moves(&[step(1, Direction::Cw, 100), step(0, Direction::Cw, 100)]).unwrap();
        assert!(before.elapsed() < Duration::from_millis(90));
    }

    #[test]
    fn a_motor_in_a_sequence_keeps_its_slot_until_the_sequence_ends() {
        let mut config = test_config();
        config.max_moving_per_board = 1;
        let (controller, logs) = connect_with(vec![SimSpec::new(1)], &config, 1);
        let mut controller = controller.unwrap();
        controller.num_motors = 3;
        let in_sequence = |motor| MotorMove { keep_slot: true, ..step(motor, Direction::Cw, 5) };
        let finish = |controller: &mut MotorController, batch| loop {
            if let Some(results) = controller.take_finished(batch) {
                return results;
            }
            controller.pump(POLL_INTERVAL).unwrap();
        };

        // Motor 2 is queued while motor 0 runs, and stays queued when motor 0's first move ends
        let first = controller.submit(&[in_sequence(0)]).unwrap();
        let waiting = controller.submit(&[step(2, Direction::Cw, 5)]).unwrap();
        finish(&mut controller, first);
        controller.pump(POLL_INTERVAL).unwrap();
        assert!(!commands(&logs[0]).contains(&"MOTOR:2 STEPS:5".to_string()), "motor 2 took the slot");

        // Motor 0's next move goes first, and if it's the last one motor 2 gets the slot after it
        let last = controller.submit(&[step(0, Direction::Ccw, 5)]).unwrap();
        finish(&mut controller, last);
        finish(&mut controller, waiting);
        let sent = commands(&logs[0]);
        let position = |text: &str| sent.iter().position(|command| command == text).unwrap();
        assert!(sent.iter().filter(|c| *c == "MOTOR:1 STEPS:5").count() == 2, "{sent:?}");
        assert!(sent.iter().rposition(|c| c == "MOTOR:1 STEPS:5").unwrap() < position("MOTOR:2 STEPS:5"), "{sent:?}");
    }

    #[test]
    fn every_new_run_starts_from_the_first_motor() {
        let mut config = test_config();
        config.long_move_start_gap_secs = 0.05;
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &config, 8);
        let mut controller = controller.unwrap();
        let spaced = |motor| MotorMove { spaced: true, ..step(motor, Direction::Cw, 100) };
        // Ending on the first board would leave the second one's turn next
        controller.run_moves(&[spaced(0)]).unwrap();
        controller.run_moves(&[spaced(0), spaced(1)]).unwrap();
        let board_1 = logs[0].lock().unwrap().move_starts.clone();
        let board_2 = logs[1].lock().unwrap().move_starts.clone();
        assert!(board_1[1] < board_2[0], "motor 1 went before motor 0");
    }

    #[test]
    fn a_motors_shorter_moves_do_not_use_up_its_boards_turn() {
        let mut config = test_config();
        config.long_move_start_gap_secs = 0.05;
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &config, 8);
        let mut controller = controller.unwrap();
        let spaced = |motor| MotorMove { spaced: true, ..step(motor, Direction::Cw, 100) };
        let batch = controller.submit(&[spaced(0), spaced(1), spaced(2), spaced(3)]).unwrap();
        // Board 1 goes first, then a shorter move there while board 2's long move is due
        while logs[0].lock().unwrap().move_starts.is_empty() {
            controller.pump(POLL_INTERVAL).unwrap();
        }
        let short = controller.submit(&[step(4, Direction::Cw, 5)]).unwrap();
        loop {
            if controller.batches.get(&batch).is_some_and(|b| b.remaining == 0) && controller.batches.get(&short).is_some_and(|b| b.remaining == 0) {
                break;
            }
            controller.pump(POLL_INTERVAL).unwrap();
        }
        let sent: Vec<String> = commands(&logs[0]);
        assert!(sent.iter().any(|c| c == "MOTOR:3 STEPS:5"));
        let board_1 = logs[0].lock().unwrap().move_starts.clone();
        let board_2 = logs[1].lock().unwrap().move_starts.clone();
        // Long moves: motor 0, motor 1, motor 2, motor 3. Board 1's starts include the short move
        assert!(board_2[0] < *board_1.last().unwrap() && *board_1.last().unwrap() < board_2[1], "{board_1:?} {board_2:?}");
    }

    #[test]
    fn a_kept_slot_is_given_up_if_no_next_move_comes() {
        let mut config = test_config();
        config.max_moving_per_board = 1;
        let (controller, _logs) = connect_with(vec![SimSpec::new(1)], &config, 1);
        let mut controller = controller.unwrap();
        controller.num_motors = 3;
        let in_sequence = MotorMove { keep_slot: true, ..step(0, Direction::Cw, 5) };
        controller.run_moves(&[in_sequence]).unwrap();
        let results = controller.run_moves(&[step(2, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Completed);
    }

    #[test]
    fn the_board_log_shows_moves_and_what_the_boards_said() {
        let (controller, _logs) = connect_with(vec![SimSpec::new(1)], &test_config(), 1);
        let mut controller = controller.unwrap();
        let path = std::env::temp_dir().join(format!("dal2_board_log_{}.log", std::process::id()));
        controller.log_board_lines_to(&path).unwrap();
        controller.run_moves(&[step(0, Direction::Cw, 5)]).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(text.contains("start motor 0 Cw 5 steps, StallGuard on"), "{text}");
        assert!(text.contains("board 1: MOTOR_COMPLETE:1:"), "{text}");
    }

    #[test]
    fn clients_share_one_schedule_so_the_start_gap_holds_across_them() {
        let mut config = test_config();
        config.min_start_gap_secs = 0.1;
        let (controller, logs) = connect_with(vec![SimSpec::new(1)], &config, 1);
        let mut controller = controller.unwrap();
        controller.num_motors = 3;
        let service = MotorService::start(controller);
        let threads: Vec<_> = [0, 2].into_iter().map(|motor| {
            let mut client = service.client();
            std::thread::spawn(move || client.run_moves(&[step(motor, Direction::Cw, 100)]).unwrap())
        }).collect();
        for thread in threads {
            assert_eq!(thread.join().unwrap()[0].outcome, MoveOutcome::Completed);
        }
        let starts = logs[0].lock().unwrap().move_starts.clone();
        assert_eq!(starts.len(), 2);
        assert!(starts[1] - starts[0] >= Duration::from_millis(90), "starts too close: {:?}", starts[1] - starts[0]);
    }

    #[test]
    fn a_slow_client_does_not_hold_up_another_on_the_same_board() {
        let mut board = SimSpec::new(1);
        board.moves.insert(1, SimMove::NeedsStop);
        let (controller, _logs) = connect_with(vec![board], &test_config(), 1);
        let mut controller = controller.unwrap();
        controller.num_motors = 3;
        let stops = controller.motor_stop_handle();
        let service = MotorService::start(controller);
        let mut slow_client = service.client();
        let slow = std::thread::spawn(move || slow_client.run_moves(&[step(0, Direction::Cw, 1000)]).unwrap());

        let mut client = service.client();
        let results = client.run_moves(&[step(2, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Completed);
        assert!(!slow.is_finished(), "motor 0 only ends when it's told to");

        stops[0].store(true, Ordering::SeqCst);
        assert_eq!(slow.join().unwrap()[0].outcome, MoveOutcome::TimedOut);
    }

    #[test]
    fn stopping_one_motor_leaves_the_others_running() {
        let mut board = SimSpec::new(1);
        board.moves.insert(1, SimMove::NeedsStop);
        let (controller, logs) = connect_with(vec![board], &test_config(), 1);
        let mut controller = controller.unwrap();
        controller.num_motors = 3;
        let stops = controller.motor_stop_handle();
        std::thread::spawn({
            let stops = stops.clone();
            move || {
                std::thread::sleep(Duration::from_millis(50));
                stops[0].store(true, Ordering::SeqCst);
            }
        });
        let results = controller.run_moves(&[step(0, Direction::Cw, 1000), step(2, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::TimedOut);
        assert_eq!(results[1].outcome, MoveOutcome::Completed);
        let sent = commands(&logs[0]);
        assert!(sent.contains(&"MOTOR:1 STOP:1".to_string()), "{sent:?}");
        assert!(!sent.contains(&"MOTOR:0 STOP:1".to_string()), "the other motor kept going: {sent:?}");

        // It stays stopped until the flag is cleared, and the others can still move
        let results = controller.run_moves(&[step(0, Direction::Cw, 5), step(2, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0], MoveResult { motor: 0, outcome: MoveOutcome::NotStarted, microsteps: Some(0) });
        assert_eq!(results[1].outcome, MoveOutcome::Completed);
    }

    #[test]
    fn stopping_a_waiting_motor_means_it_never_starts() {
        let mut config = test_config();
        config.max_moving_per_board = 1;
        let mut board = SimSpec::new(1);
        board.moves.insert(1, SimMove::NeedsStop);
        let (controller, logs) = connect_with(vec![board], &config, 1);
        let mut controller = controller.unwrap();
        controller.num_motors = 3;
        let stops = controller.motor_stop_handle();
        std::thread::spawn({
            let stops = stops.clone();
            move || {
                std::thread::sleep(Duration::from_millis(50));
                stops[2].store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(50));
                stops[0].store(true, Ordering::SeqCst);
            }
        });
        let results = controller.run_moves(&[step(0, Direction::Cw, 1000), step(2, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::TimedOut);
        assert_eq!(results[1], MoveResult { motor: 2, outcome: MoveOutcome::NotStarted, microsteps: Some(0) });
        assert!(!commands(&logs[0]).contains(&"MOTOR:2 STEPS:5".to_string()));
    }

    #[test]
    fn cancelling_stops_running_moves_and_skips_waiting_ones() {
        let mut config = test_config();
        config.max_moving_per_board = 1;
        let mut board = SimSpec::new(1);
        board.moves.insert(1, SimMove::NeedsStop);
        let (controller, logs) = connect_with(vec![board], &config, 1);
        // String 0 runs first and only ends when stopped, so string 2 is still waiting
        let (mut controller, _config) = (controller.unwrap(), config);
        controller.num_motors = 3;
        let cancel = controller.cancel_handle();
        std::thread::spawn({
            let cancel = cancel.clone();
            move || {
                std::thread::sleep(Duration::from_millis(50));
                cancel.store(true, Ordering::SeqCst);
            }
        });
        let started = Instant::now();
        let results = controller.run_moves(&[step(0, Direction::Cw, 1000), step(2, Direction::Cw, 1000)]).unwrap();
        assert!(started.elapsed() < Duration::from_secs(1), "didn't wait for the moves");
        assert_eq!(results[0].outcome, MoveOutcome::TimedOut);
        assert_eq!(results[0].microsteps, Some(1000 * 256 / 4));
        assert_eq!(results[1], MoveResult { motor: 2, outcome: MoveOutcome::NotStarted, microsteps: Some(0) });
        assert!(commands(&logs[0]).contains(&"MOTOR:0 STOP:1".to_string()));
        assert!(!commands(&logs[0]).contains(&"MOTOR:2 STEPS:1000".to_string()));

        // Still cancelled, so nothing moves until the flag is cleared
        let results = controller.run_moves(&[step(2, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::NotStarted);
        cancel.store(false, Ordering::SeqCst);
        let results = controller.run_moves(&[step(2, Direction::Cw, 5)]).unwrap();
        assert_eq!(results[0].outcome, MoveOutcome::Completed);
    }

    #[test]
    fn speed_changes_reach_both_boards_and_the_timeouts() {
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 8);
        let mut controller = controller.unwrap();
        controller.set_speed(50).unwrap();
        assert_eq!(controller.speed, 50);
        assert!(controller.set_speed(0).is_err());
        controller.run_moves(&[step(0, Direction::Cw, 1), step(1, Direction::Cw, 1)]).unwrap();
        for log in &logs {
            assert!(commands(log).contains(&"MOTOR:0 SPEED:50".to_string()));
        }
    }

    #[test]
    fn no_moves_returns_straight_away() {
        let (controller, _logs) = connect_with(vec![SimSpec::new(1)], &test_config(), 1);
        assert_eq!(controller.unwrap().run_moves(&[]).unwrap(), Vec::<MoveResult>::new());
    }

    #[test]
    fn bad_requests_are_refused_without_moving_anything() {
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 4);
        let mut controller = controller.unwrap();
        assert!(controller.run_moves(&[step(4, Direction::Cw, 1)]).is_err());
        assert!(controller.run_moves(&[step(0, Direction::Cw, 1), step(0, Direction::Ccw, 1)]).is_err());
        assert!(controller.run_moves(&[step(0, Direction::Cw, 0)]).is_err());
        assert!(!commands(&logs[0]).iter().any(|c| c.contains("STEPS")));
    }

    #[test]
    fn dropping_the_controller_stops_the_motors() {
        let (controller, logs) = connect_with(vec![SimSpec::new(1), SimSpec::new(2)], &test_config(), 8);
        drop(controller.unwrap());
        std::thread::sleep(Duration::from_millis(50));
        for log in &logs {
            assert!(commands(log).contains(&"MOTOR:0 STOP:1".to_string()));
        }
    }

    // Real serial port objects, including their read timeouts, through pseudo-terminals. macOS
    // can't set a baud rate on a pseudo-terminal, so opening a port by name isn't covered here.
    #[cfg(unix)]
    #[test]
    fn runs_through_real_serial_port_objects() {
        use serialport::{SerialPort, TTYPort};
        let mut links = Vec::new();
        let mut logs = Vec::new();
        for id in [2, 1] {
            let (mut board_end, mut host_end) = TTYPort::pair().expect("pseudo-terminal");
            board_end.set_timeout(Duration::from_millis(5)).unwrap();
            host_end.set_timeout(Duration::from_millis(100)).unwrap();
            let board_reader = board_end.try_clone_native().unwrap();
            logs.push(spawn_board(SimSpec::new(id), board_reader, board_end));
            links.push(BoardLink {
                port_name: format!("pty{id}"),
                reader: Box::new(host_end.try_clone_native().unwrap()),
                writer: Box::new(host_end),
            });
        }
        let mut controller = MotorController::from_links(links, &test_config(), 8).unwrap();
        let results = controller.run_moves(&[step(0, Direction::Cw, 3), step(1, Direction::Ccw, 3)]).unwrap();
        assert_eq!(results[0].microsteps, Some(768));
        assert_eq!(results[1].microsteps, Some(-768));
        assert!(commands(&logs[1]).contains(&"MOTOR:1 STEPS:3".to_string()));
    }
}
