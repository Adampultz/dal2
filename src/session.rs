use crate::config::Config;
use crate::motors::{MOTORS_PER_BOARD, MotorClient, MotorController, MotorService, MoveRunner, NUM_BOARDS};
use crate::positioner::{Command, HELP, Positioner, Target, parse_command};
use crate::tuners::Tuners;
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

/// Everything a session reacts to, whichever thread it came from.
pub enum Event {
    Line(String),
    EndOfInput,
    /// Ctrl-C, a kill or a closed terminal
    Interrupt,
    Finished(Box<FinishedCommand>),
}

/// A command that ran on its own thread, with what it found out.
pub struct FinishedCommand {
    motors: Vec<usize>,
    positioner: Positioner<MotorClient>,
    text: Result<String>,
}

/// What to do after an event.
#[derive(Debug, Default, PartialEq)]
pub struct Step {
    pub text: String,
    pub quit: bool,
}

/// Runs typed commands side by side. Each one gets a copy of what's known about the motors and
/// its own thread, so a motor can be told what to do while others are still moving, and what a
/// command found out is brought back when it ends. A motor only ever runs one command at a time.
pub struct Session {
    positioner: Positioner<MotorClient>,
    service: MotorService,
    events: Sender<Event>,
    motor_stops: Arc<[AtomicBool; NUM_BOARDS * MOTORS_PER_BOARD]>,
    cancel: Arc<AtomicBool>,
    busy: Vec<bool>,
    listening: bool,
    // Lines from a script wait their turn, since nobody is there to retype a refused command
    one_at_a_time: bool,
    waiting_lines: VecDeque<String>,
    input_ended: bool,
}

impl Session {
    /// `typing` says whether a person is typing the commands, rather than a script.
    pub fn new(controller: MotorController, config: &Config, num_motors: usize, events: Sender<Event>, typing: bool) -> Result<Self> {
        let motor_stops = controller.motor_stop_handle();
        let cancel = controller.cancel_handle();
        let service = MotorService::start(controller);
        let tuners = Tuners::new(service.client(), &config.motors, num_motors)?;
        Ok(Self {
            positioner: Positioner::new(tuners, config),
            service,
            events,
            motor_stops,
            cancel,
            busy: vec![false; num_motors],
            listening: false,
            one_at_a_time: !typing,
            waiting_lines: VecDeque::new(),
            input_ended: false,
        })
    }

    /// An `Err` means the boards can't be relied on any more.
    pub fn handle(&mut self, event: Event) -> Result<Step> {
        let mut step = Step::default();
        match event {
            Event::Line(line) => {
                if self.one_at_a_time && self.anything_running() {
                    self.waiting_lines.push_back(line);
                } else {
                    self.handle_line(&line, &mut step);
                }
            }
            Event::EndOfInput => self.input_ended = true,
            Event::Interrupt => {
                if self.anything_running() {
                    self.stop_everything_running();
                    step.text.push_str("Stopping...\n");
                } else {
                    step.quit = true;
                }
            }
            Event::Finished(finished) => self.handle_finished(*finished, &mut step)?,
        }
        while !step.quit && !self.anything_running() {
            let Some(line) = self.waiting_lines.pop_front() else {
                break;
            };
            self.handle_line(&line, &mut step);
        }
        if self.input_ended && !self.anything_running() && self.waiting_lines.is_empty() {
            step.quit = true;
        }
        Ok(step)
    }

    fn anything_running(&self) -> bool {
        self.listening || self.busy.iter().any(|busy| *busy)
    }

    fn stop_everything_running(&self) {
        for (motor, busy) in self.busy.iter().enumerate() {
            if *busy {
                self.motor_stops[motor].store(true, Ordering::SeqCst);
            }
        }
        if self.listening {
            self.cancel.store(true, Ordering::SeqCst);
        }
    }

    fn handle_line(&mut self, line: &str, step: &mut Step) {
        let command = match parse_command(line) {
            Ok(Some(command)) => command,
            Ok(None) => return,
            Err(message) => {
                step.text.push_str(&message);
                step.text.push('\n');
                return;
            }
        };
        match command {
            Command::Stop(target) => self.handle_stop(target, step),
            Command::Quit => {
                self.stop_everything_running();
                self.service.client().stop_all();
                step.text.push_str("Stopped\n");
                step.quit = true;
            }
            Command::Help => {
                step.text.push_str(HELP);
                step.text.push('\n');
            }
            Command::Status => self.show_status(step),
            Command::Speed(_) | Command::Listen(_) if self.anything_running() => {
                step.text.push_str("That has to wait until all motors have finished\n");
            }
            Command::Speed(_) => {
                // Quick, and nothing else can be happening
                match self.positioner.run(command) {
                    Ok(text) => step.text.push_str(&text),
                    Err(error) => step.text.push_str(&format!("{error:#}\n")),
                }
            }
            Command::Listen(_) => {
                self.listening = true;
                self.start_command(command, Vec::new());
            }
            _ => self.start_moving_command(command, step),
        }
    }

    fn handle_stop(&mut self, target: Target, step: &mut Step) {
        match target {
            Target::All if self.anything_running() => {
                self.stop_everything_running();
                step.text.push_str("Stopping all motors...\n");
            }
            Target::All => {
                self.service.client().stop_all();
                step.text.push_str("Told all motors to stop\n");
            }
            Target::One(motor) => match self.positioner.motors(target) {
                Err(message) => {
                    step.text.push_str(&message);
                    step.text.push('\n');
                }
                Ok(_) if self.busy[motor] => {
                    self.motor_stops[motor].store(true, Ordering::SeqCst);
                    step.text.push_str(&format!("Stopping motor {motor}...\n"));
                }
                Ok(_) => step.text.push_str(&format!("Motor {motor} isn't moving\n")),
            },
        }
    }

    fn show_status(&mut self, step: &mut Step) {
        let text = self.positioner.run(Command::Status).unwrap_or_default();
        for (motor, line) in text.lines().enumerate() {
            step.text.push_str(line);
            if self.busy[motor] {
                step.text.push_str(" (running a command)");
            }
            step.text.push('\n');
        }
    }

    fn start_moving_command(&mut self, command: Command, step: &mut Step) {
        if self.listening {
            step.text.push_str("That has to wait until 'listen' has finished\n");
            return;
        }
        let motors = match self.positioner.motors_moved_by(command) {
            Ok(motors) => motors,
            Err(message) => {
                step.text.push_str(&message);
                step.text.push('\n');
                return;
            }
        };
        let in_use: Vec<String> = motors.iter().filter(|motor| self.busy[**motor]).map(usize::to_string).collect();
        if !in_use.is_empty() {
            step.text.push_str(&format!(
                "Motor {} still running a command. Let it finish, or stop it first\n",
                in_use.join(", ")
            ));
            return;
        }
        for motor in &motors {
            self.busy[*motor] = true;
        }
        self.start_command(command, motors);
    }

    fn start_command(&mut self, command: Command, motors: Vec<usize>) {
        let mut positioner = self.positioner.fork(self.service.client());
        let events = self.events.clone();
        std::thread::spawn(move || {
            let text = positioner.run(command);
            let _ = events.send(Event::Finished(Box::new(FinishedCommand { motors, positioner, text })));
        });
    }

    fn handle_finished(&mut self, finished: FinishedCommand, step: &mut Step) -> Result<()> {
        let FinishedCommand { motors, positioner, text } = finished;
        self.positioner.absorb(&positioner, &motors);
        for motor in &motors {
            self.busy[*motor] = false;
            self.motor_stops[*motor].store(false, Ordering::SeqCst);
        }
        if motors.is_empty() {
            self.listening = false;
            self.cancel.store(false, Ordering::SeqCst);
        }
        step.text.push_str(&text.map_err(|error| anyhow!("{error:#}"))?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motors::BoardLink;
    use crate::motors::tests::pipe;
    use crate::tuners::tests::{SimTuner, SimTuners, spawn_board};
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::Duration;

    struct Rig {
        session: Session,
        events: Receiver<Event>,
        boards: [SimTuners; 2],
    }

    // Two motors on each board. The start gap makes each homing take a while, which is what
    // gives the tests time to do something during it.
    fn rig(typing: bool) -> Rig {
        let mut config = Config::default();
        config.random_seed = Some(214);
        config.motors.boot_timeout_secs = 1.0;
        config.motors.move_timeout_margin_secs = 0.0;
        config.motors.stop_timeout_secs = 0.05;
        config.motors.min_start_gap_secs = 0.1;
        config.motors.long_move_start_gap_secs = 0.0;
        config.motors.motor_range = vec![8500; 4];
        config.motors.start_extents = vec![(1000, 2000); 4];
        let mut links = Vec::new();
        let mut boards = Vec::new();
        for id in [1_u8, 2] {
            let board: SimTuners = Arc::new(Mutex::new(HashMap::new()));
            for channel in [1, 2] {
                board.lock().unwrap().insert(channel, SimTuner { true_position: 3000, ..Default::default() });
            }
            let (to_board, from_host) = pipe();
            let (to_host, from_board) = pipe();
            spawn_board(id, board.clone(), from_host, to_host);
            links.push(BoardLink { port_name: format!("sim{id}"), reader: Box::new(from_board), writer: Box::new(to_board) });
            boards.push(board);
        }
        let controller = MotorController::from_links(links, &config.motors, 4).unwrap();
        let (sender, events) = channel();
        let session = Session::new(controller, &config, 4, sender, typing).unwrap();
        let boards: [SimTuners; 2] = boards.try_into().unwrap_or_else(|_| unreachable!());
        Rig { session, events, boards }
    }

    impl Rig {
        fn type_line(&mut self, line: &str) -> Step {
            self.session.handle(Event::Line(line.to_string())).unwrap()
        }

        // Everything that happens until nothing is running any more
        fn finish(&mut self) -> String {
            let mut text = String::new();
            while self.session.anything_running() {
                let event = self.events.recv_timeout(Duration::from_secs(20)).expect("a command never finished");
                text.push_str(&self.session.handle(event).unwrap().text);
            }
            text
        }
    }

    #[test]
    fn a_motor_can_start_while_another_is_moving() {
        let mut rig = rig(true);
        assert_eq!(rig.type_line("0 home").text, "");
        assert!(rig.session.busy[0]);
        // Motor 1 is on the other board and motor 2 on the same one
        assert_eq!(rig.type_line("1 home").text, "");
        assert_eq!(rig.type_line("2 home").text, "");
        assert!(rig.session.busy[0] && rig.session.busy[1] && rig.session.busy[2]);

        let text = rig.finish();
        for motor in 0..3 {
            assert!(text.contains(&format!("Motor {motor}: homed, position 400")), "{text}");
        }
        let status = rig.type_line("status").text;
        assert!(status.contains("Motor 0: position 400") && status.contains("Motor 2: position 400"), "{status}");
        assert!(status.contains("Motor 3: position unknown"), "{status}");
        assert!(!status.contains("running a command"), "{status}");
    }

    #[test]
    fn a_busy_motor_refuses_another_command_until_it_is_done() {
        let mut rig = rig(true);
        rig.type_line("0 home");
        assert!(rig.type_line("0 ccw 100").text.contains("Motor 0 still running"));
        assert!(rig.type_line("home").text.contains("Motor 0 still running"), "all motors includes it");
        assert!(rig.type_line("random").text.contains("Motor 0 still running"));
        assert!(rig.type_line("status").text.contains("(running a command)"));
        let text = rig.finish();
        assert!(text.contains("Motor 0: homed"), "{text}");
        assert!(rig.type_line("0 ccw 100").text.is_empty());
        assert!(rig.finish().contains("Motor 0: done, moved 100 steps, position 500"));
    }

    #[test]
    fn stopping_one_motor_leaves_the_other_commands_running() {
        let mut rig = rig(true);
        rig.type_line("0 home");
        rig.type_line("1 home");
        assert!(rig.type_line("1 stop").text.contains("Stopping motor 1"));
        let text = rig.finish();
        assert!(text.contains("Motor 0: homed, position 400"), "{text}");
        assert!(text.contains("Motor 1: NO ANSWER, refused or interrupted, position unknown"), "{text}");

        // The stop is over, so motor 1 takes commands again
        rig.type_line("1 home");
        assert!(rig.finish().contains("Motor 1: homed, position 400"));
    }

    #[test]
    fn stop_and_ctrl_c_stop_everything_and_the_session_carries_on() {
        let mut rig = rig(true);
        rig.type_line("0 home");
        rig.type_line("1 home");
        assert!(rig.type_line("stop").text.contains("Stopping all motors"));
        let text = rig.finish();
        assert!(text.contains("Motor 0: NO ANSWER") && text.contains("Motor 1: NO ANSWER"), "{text}");

        rig.type_line("0 home");
        let step = rig.session.handle(Event::Interrupt).unwrap();
        assert!(step.text.contains("Stopping") && !step.quit);
        assert!(rig.finish().contains("Motor 0: NO ANSWER"));

        // With nothing running, Ctrl-C leaves
        assert!(rig.session.handle(Event::Interrupt).unwrap().quit);
    }

    #[test]
    fn stopping_a_motor_that_is_not_moving_says_so() {
        let mut rig = rig(true);
        rig.type_line("0 home");
        assert!(rig.type_line("1 stop").text.contains("Motor 1 isn't moving"));
        assert!(rig.type_line("9 stop").text.contains("no motor 9"));
        assert!(rig.finish().contains("Motor 0: homed"), "motor 0 wasn't affected");
    }

    #[test]
    fn speed_and_listen_wait_for_all_motors() {
        let mut rig = rig(true);
        rig.type_line("0 home");
        assert!(rig.type_line("speed 100").text.contains("has to wait"));
        assert!(rig.type_line("listen 1").text.contains("has to wait"));
        rig.finish();
        assert!(rig.type_line("speed 100").text.contains("Speed set to 100"));

        // Listening can be cut short, and nothing can start during it
        rig.type_line("listen 60");
        assert!(rig.type_line("0 ccw 10").text.contains("until 'listen' has finished"));
        rig.session.handle(Event::Interrupt).unwrap();
        rig.finish();
        assert!(rig.type_line("0 ccw 10").text.is_empty());
        assert!(rig.finish().contains("Motor 0: done"));
    }

    #[test]
    fn what_one_command_finds_out_does_not_undo_another() {
        let mut rig = rig(true);
        rig.type_line("0 home");
        rig.finish();
        rig.type_line("0 ccw 100");
        rig.type_line("1 home");
        rig.finish();
        // Motor 1's command started from a copy made while motor 0 was moving
        let status = rig.type_line("status").text;
        assert!(status.contains("Motor 0: position 500"), "{status}");
        assert!(status.contains("Motor 1: position 400"), "{status}");
    }

    #[test]
    fn a_script_runs_its_commands_in_order() {
        let mut rig = rig(false);
        rig.type_line("0 home");
        // These wait, instead of being refused
        assert_eq!(rig.type_line("0 ccw 100").text, "");
        assert_eq!(rig.type_line("status").text, "");
        rig.session.handle(Event::EndOfInput).unwrap();
        let mut text = String::new();
        let mut quit = false;
        while !quit {
            let event = rig.events.recv_timeout(Duration::from_secs(20)).expect("the script never finished");
            let step = rig.session.handle(event).unwrap();
            text.push_str(&step.text);
            quit = step.quit;
        }
        let (homed, moved) = (text.find("Motor 0: homed").unwrap(), text.find("Motor 0: done").unwrap());
        assert!(homed < moved, "{text}");
        assert!(text.contains("Motor 0: position 500"), "{text}");
    }

    #[test]
    fn real_motion_matches_what_is_reported() {
        let mut rig = rig(true);
        rig.type_line("0 home");
        rig.type_line("3 home");
        rig.finish();
        // Motor 0 is board 1's first motor, and motor 3 board 2's second
        assert_eq!(rig.boards[0].lock().unwrap()[&1].true_position, 400);
        assert_eq!(rig.boards[1].lock().unwrap()[&2].true_position, 400);
        assert_eq!(rig.boards[0].lock().unwrap()[&2].true_position, 3000, "motor 2 stayed put");
    }
}
