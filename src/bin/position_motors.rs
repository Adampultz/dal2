// Turns individual motors from typed commands, outside training: moving them, finding the
// stops, and checking them. Commands can be given while other motors are moving.
// Usage: cargo run --release --bin position_motors -- [--ports <port1>,<port2>] [--motors <count>] [--keep-drivers-on]
use anyhow::{Context, Result, bail};
use dal2::config::Config;
use dal2::motors::MotorController;
use dal2::positioner::HELP;
use dal2::session::{Event, Session};
use std::io::{IsTerminal, Write};
use std::sync::mpsc::channel;

fn main() -> Result<()> {
    let mut config = Config::default();
    let mut num_motors = config.env.k;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ports" => {
                let ports = args.next().context("--ports needs a comma-separated list")?;
                config.motors.ports = ports.split(',').map(str::to_string).collect();
            }
            "--motors" => {
                let count = args.next().context("--motors needs a count")?;
                num_motors = count.parse().context("--motors needs a whole number")?;
            }
            // Holds every motor at its standstill current, so expect some buzzing and more power use
            "--keep-drivers-on" => config.motors.idle_powerdown = false,
            other => bail!("unknown option {other}. Use --ports <port1>,<port2>, --motors <count> and --keep-drivers-on"),
        }
    }

    println!("Connecting to {:?}...", config.motors.ports);
    let mut controller = MotorController::connect(&config.motors, num_motors)?;
    // Everything the boards report, for working out afterwards what a motor did
    let log_folder = std::path::Path::new("stats/motor_logs");
    std::fs::create_dir_all(log_folder).context("failed to create stats/motor_logs")?;
    let log_path = log_folder.join(format!("{}.log", chrono::Local::now().format("%Y-%m-%d-%H-%M-%S")));
    controller.log_board_lines_to(&log_path)?;
    println!("Logging what the boards report to {}", log_path.display());

    let (events, incoming) = channel();
    let typing = std::io::stdin().is_terminal();
    let mut session = Session::new(controller, &config, num_motors, events.clone(), typing)?;

    let interrupts = events.clone();
    ctrlc::set_handler(move || {
        let _ = interrupts.send(Event::Interrupt);
    })
    .context("failed to set the Ctrl-C handler")?;

    // Typed lines are read on their own thread, so commands work while motors are moving
    std::thread::spawn(move || {
        loop {
            let mut line = String::new();
            match std::io::stdin().read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            if events.send(Event::Line(line)).is_err() {
                return;
            }
        }
        let _ = events.send(Event::EndOfInput);
    });

    println!("Connected, with {num_motors} motors. Positions are unknown until homed.\n\n{HELP}\n");
    print!("> ");
    std::io::stdout().flush()?;
    while let Ok(event) = incoming.recv() {
        // A command finishing interrupts whatever is being typed, so it gets its own line
        let start_on_new_line = typing && matches!(event, Event::Finished(_) | Event::Interrupt);
        // Boards that reboot or go missing are reported and handled, so an error here is unexpected
        let step = session.handle(event)?;
        if start_on_new_line {
            println!();
        }
        print!("{}", step.text);
        if step.quit {
            break;
        }
        print!("> ");
        std::io::stdout().flush()?;
    }
    Ok(())
}
