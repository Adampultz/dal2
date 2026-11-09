// Plays the environment in real time (target left, instrument right) for a few steps
// with a fixed action, and prints the reward next to the headless reward for the
// same states. Usage: cargo run --release --bin audio_test -- [steps] [gain]
use dal2::config::Config;
use dal2::env::EnvHandler;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10);
    let gain: Option<f32> = args.get(2).and_then(|s| s.parse().ok());

    let mut config = Config::default();
    // This compares real time with headless, so both have to get the same target and starts
    config.random_seed = Some(214);
    if let Some(gain) = gain {
        config.audio.output_gain = gain;
    }
    let mut headless_config = config.clone();
    headless_config.headless = true;
    config.headless = false;

    // Same seed, so both environments draw the same target and start state
    let mut realtime_env = EnvHandler::new(&config)?;
    let mut headless_env = EnvHandler::new(&headless_config)?;
    realtime_env.reset()?;
    headless_env.reset()?;

    let num_params = realtime_env.get_action_len();
    // Every gate open, every parameter up by half the maximum step
    let action = vec![0.5_f32; num_params];
    let gates = vec![1.0_f32; num_params];

    println!("step | reward real time | reward headless");
    for step in 0..steps {
        let (_, reward_realtime, ..) = realtime_env.step(&action, &gates)?;
        let (_, reward_headless, ..) = headless_env.step(&action, &gates)?;
        println!("{step:4} | {reward_realtime:16.4} | {reward_headless:15.4}");
    }
    Ok(())
}
