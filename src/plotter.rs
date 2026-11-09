use crate::config::Config;
use crate::logger::{EpisodeLogger, LogEntry, RolloutLogger};
use plotters::coord::Shift;
use plotters::prelude::*;
use std::error::Error;
use std::fs;
use std::path::Path;

type Area<'a> = DrawingArea<SVGBackend<'a>, Shift>;
type PlotResult = Result<(), Box<dyn Error>>;

/// One color per series / oscillator (cycled if there are more than eight).
const COLORS: [RGBColor; 8] = [
    RGBColor(31, 119, 180),
    RGBColor(255, 127, 14),
    RGBColor(44, 160, 44),
    RGBColor(214, 39, 40),
    RGBColor(148, 103, 189),
    RGBColor(140, 86, 75),
    RGBColor(227, 119, 194),
    RGBColor(127, 127, 127),
];

const WIDTH: u32 = 1200;
const HEADER_HEIGHT: u32 = 60;
const PANEL_HEIGHT: u32 = 260;
const SCATTER_HEIGHT: u32 = 520;
/// Upper bound on the number of points in the end-position scatter (keeps the SVG small).
const MAX_SCATTER_POINTS: usize = 15_000;

fn config_summary(config: &Config) -> Vec<String> {
    vec![
        format!(
            "Agent: {}, Env: {}, k: {}, seed: {}, hidden: {:?}",
            config.agent,
            config.env.environment,
            config.env.k,
            config.random_seed.map_or("none".to_string(), |s| s.to_string()),
            config.nn.hidden_sizes,
        ),
        format!(
            "weights W/L/M {}/{}/{} | penalties move {} boundary {} margin {} ({} oct) | entropy {} gates {} | amp {}..{} (step {})",
            config.reward.wasserstein_weight,
            config.reward.rms_weight,
            config.reward.mssl_weight,
            config.reward.movement_penalty,
            config.reward.boundary_penalty,
            config.reward.margin_overshoot_penalty,
            config.env.freq_margin_octaves,
            config.ppo.entropy_coeff,
            config.ppo.gate_entropy_coeff,
            config.env.amp_min,
            config.env.amp_max,
            config.env.amp_pct_ceiling,
        ),
    ]
}

fn draw_config_header(area: &Area, config: &Config) -> PlotResult {
    let summary = config_summary(config);
    for (i, line) in summary.iter().enumerate() {
        area.draw_text(
            line,
            &("monospace", 13).into_text_style(area),
            (10, 8 + i as i32 * 18),
        )?;
    }
    Ok(())
}

/// Reads a log file and writes `rollouts.svg` and `episodes.svg` to `stats/plots/<log name>/`.
pub fn plot_log(path: &String) {
    if let Err(e) = try_plot_log(path) {
        eprintln!("Plotting failed: {e}");
    }
}

fn try_plot_log(path: &String) -> PlotResult {
    let file_contents = fs::read_to_string(path)?;

    // --- Parse log entries ---

    let mut config: Option<Config> = None;
    let mut episode_lines: Vec<EpisodeLogger> = Vec::new();
    let mut rollout_lines: Vec<RolloutLogger> = Vec::new();

    for line in file_contents.lines() {
        let entry: LogEntry = serde_json::from_str(line)?;
        match entry {
            LogEntry::Config(c) => config = Some(c),
            LogEntry::Episode(e) => episode_lines.push(e),
            LogEntry::RollOut(r) => rollout_lines.push(r),
            LogEntry::Step(_) | LogEntry::Reset(_) | LogEntry::Target(_) => {}
        }
    }

    let config = config.ok_or("log file has no config entry")?;
    if rollout_lines.is_empty() {
        return Err("no rollouts in this log".into());
    }

    // --- Create output folder ---

    let stem = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown_run");
    let folder = format!("stats/plots/{}", stem);
    fs::create_dir_all(&folder)?;

    let rollout_path = format!("{}/rollouts.svg", folder);
    plot_rollouts(&rollout_path, &config, &rollout_lines)?;
    println!("wrote {rollout_path}");

    if episode_lines.is_empty() {
        println!("no episodes in this log, skipping episodes.svg");
    } else {
        let episode_path = format!("{}/episodes.svg", folder);
        plot_episodes(&episode_path, &config, &episode_lines)?;
        println!("wrote {episode_path}");
    }
    Ok(())
}

// =========================================================================
// Rollouts: training dynamics, one value per rollout
// =========================================================================

fn plot_rollouts(out: &str, config: &Config, rollouts: &[RolloutLogger]) -> PlotResult {
    let rollout_steps = config.ppo.rollout_steps.max(1) as f64;
    let x: Vec<f64> = (1..=rollouts.len()).map(|i| i as f64 * rollout_steps).collect();
    let col = |f: &dyn Fn(&RolloutLogger) -> f64| -> Vec<f64> { rollouts.iter().map(f).collect() };

    let num_panels = 12;
    let height = HEADER_HEIGHT + num_panels * PANEL_HEIGHT;
    let root = SVGBackend::new(out, (WIDTH, height)).into_drawing_area();
    root.fill(&WHITE)?;
    let (header, body) = root.split_vertically(HEADER_HEIGHT);
    draw_config_header(&header, config)?;
    let panels = body.split_evenly((num_panels as usize, 1));

    line_panel(&panels[0], "Mean reward", &x, &[("reward", col(&|r| r.mean_reward as f64))], false, None)?;
    line_panel(&panels[1], "Critic loss (log)", &x, &[("value loss", col(&|r| r.value_loss as f64))], true, None)?;
    line_panel(
        &panels[2],
        "Critic explained variance (clipped at -1)",
        &x,
        &[("explained variance", col(&|r| (r.explained_variance as f64).max(-1.0)))],
        false,
        Some((-1.0, 1.0)),
    )?;
    line_panel(
        &panels[3],
        "Entropy",
        &x,
        &[
            ("continuous", col(&|r| r.entropy_continuous as f64)),
            ("gates", col(&|r| r.entropy_gates as f64)),
        ],
        false,
        None,
    )?;
    line_panel(
        &panels[4],
        "Gradient norms before clipping (log)",
        &x,
        &[
            ("policy", col(&|r| r.policy_gradient_norms as f64)),
            ("value", col(&|r| r.value_gradient_norms as f64)),
        ],
        true,
        None,
    )?;
    line_panel(
        &panels[5],
        "Open-gate share",
        &x,
        &[
            ("frequency", col(&|r| r.open_gate_share_freq as f64)),
            ("amplitude", col(&|r| r.open_gate_share_amp as f64)),
        ],
        false,
        Some((0.0, 1.0)),
    )?;
    line_panel(
        &panels[6],
        "Edges: mean overshoot per step (octaves)",
        &x,
        &[
            ("push past hard limit", col(&|r| r.mean_action_overshoot as f64)),
            ("depth in margin", col(&|r| r.mean_margin_overshoot as f64)),
        ],
        false,
        None,
    )?;
    line_panel(
        &panels[7],
        "Learning rate",
        &x,
        &[("actor", col(&|r| r.actor_lr)), ("critic", col(&|r| r.critic_lr))],
        true,
        None,
    )?;
    line_panel(&panels[8], "Mean KL divergence", &x, &[("kl div", col(&|r| r.kl_divergence_mean as f64))], false, None)?;
    line_panel(&panels[9], "Mean KL divergence clip ratio", &x, &[("kl div kl_div_clip_frac_mean", col(&|r| r.kl_div_clip_frac_mean as f64))], false, None)?;
    let target_entropy = config.ppo.target_entropy_per_dim as f64;
    line_panel(
        &panels[10],
        "Continuous entropy per open dimension",
        &x,
        &[
            ("per open dimension", col(&|r| r.entropy_per_dim as f64)),
            ("target", col(&|_| target_entropy)),
        ],
        false,
        None,
    )?;
    line_panel(&panels[11], "Entropy coefficient (log)", &x, &[("coefficient", col(&|r| r.entropy_coeff as f64))], true, None)?;
    root.present()?;
    Ok(())
}

// =========================================================================
// Episodes: task outcomes, from each episode's end state
// =========================================================================

/// Outcome of one episode, with instrument and target oscillators matched by sorting
/// both sets by frequency (the lowest oscillator is compared with the lowest target, etc.).
struct EpisodeOutcome {
    error_cents: Vec<f64>,
    all_within_200: f64,
    all_within_50: f64,
    at_limit: f64,
    in_margin: f64,
}

fn episode_outcome(e: &EpisodeLogger, f_min: f64, f_max: f64, safe_min: f64, safe_max: f64) -> Option<EpisodeOutcome> {
    if e.end_freqs.len() != e.target_freq.len() || e.end_freqs.is_empty() {
        return None;
    }
    let mut ends: Vec<f64> = e.end_freqs.iter().map(|&f| f as f64).collect();
    let mut targets: Vec<f64> = e.target_freq.iter().map(|&f| f as f64).collect();
    ends.sort_by(|a, b| a.partial_cmp(b).unwrap());
    targets.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let error_cents: Vec<f64> = ends.iter().zip(&targets).map(|(a, t)| ((a / t).log2() * 1200.0).abs()).collect();
    let all_within = |c: f64| if error_cents.iter().all(|&e| e < c) { 1.0 } else { 0.0 };
    Some(EpisodeOutcome {
        all_within_200: all_within(200.0),
        all_within_50: all_within(50.0),
        at_limit: ends.iter().filter(|&&f| f <= f_min * 1.0005 || f >= f_max * 0.9995).count() as f64,
        in_margin: ends.iter().filter(|&&f| f < safe_min || f > safe_max).count() as f64,
        error_cents,
    })
}

fn plot_episodes(out: &str, config: &Config, episodes: &[EpisodeLogger]) -> PlotResult {
    let horizon = config.env.episode_horizon.max(1) as f64;
    let f_min = if config.env.freq_min_hz > 0.0 { config.env.freq_min_hz as f64 } else { 20.0 };
    let f_max = if config.env.freq_max_hz > 0.0 { config.env.freq_max_hz as f64 } else { 8000.0 };
    let margin_factor = 2f64.powf(config.env.freq_margin_octaves as f64);
    let (safe_min, safe_max) = (f_min * margin_factor, f_max / margin_factor);

    let outcomes: Vec<EpisodeOutcome> = episodes
        .iter()
        .filter_map(|e| episode_outcome(e, f_min, f_max, safe_min, safe_max))
        .collect();
    if outcomes.is_empty() {
        return Err("no usable episodes in this log".into());
    }
    let k = outcomes[0].error_cents.len();

    // Episode outcomes are noisy: summarize them over sliding windows.
    let window = (outcomes.len() / 20).clamp(10, 200);
    let wins = sliding_windows(outcomes.len(), window);
    let x: Vec<f64> = wins.iter().map(|&(_, end)| end as f64 * horizon).collect();
    let over = |f: &dyn Fn(&[EpisodeOutcome]) -> f64| -> Vec<f64> { wins.iter().map(|&(s, e)| f(&outcomes[s..e])).collect() };

    let partial_names: Vec<String> = (1..=k).map(|j| format!("partial {j}")).collect();
    let error_series: Vec<(&str, Vec<f64>)> = (0..k)
        .map(|j| {
            let v = over(&|w| median(w.iter().map(|o| o.error_cents[j]).collect()).max(1.0));
            (partial_names[j].as_str(), v)
        })
        .collect();

    let height = HEADER_HEIGHT + 3 * PANEL_HEIGHT + SCATTER_HEIGHT;
    let root = SVGBackend::new(out, (WIDTH, height)).into_drawing_area();
    root.fill(&WHITE)?;
    let (header, body) = root.split_vertically(HEADER_HEIGHT);
    draw_config_header(&header, config)?;
    let (upper, scatter_area) = body.split_vertically(3 * PANEL_HEIGHT);
    let panels = upper.split_evenly((3, 1));

    line_panel(
        &panels[0],
        &format!("Median error per partial, cents (log, window {window} episodes)"),
        &x,
        &error_series,
        true,
        None,
    )?;
    line_panel(
        &panels[1],
        "Share of episodes with all partials in tune",
        &x,
        &[
            ("all within 200 cents", over(&|w| mean_of(w, |o| o.all_within_200))),
            ("all within 50 cents", over(&|w| mean_of(w, |o| o.all_within_50))),
        ],
        false,
        Some((0.0, 1.0)),
    )?;
    line_panel(
        &panels[2],
        "Oscillators per episode at the edges",
        &x,
        &[
            ("at hard limit", over(&|w| mean_of(w, |o| o.at_limit))),
            ("in margin", over(&|w| mean_of(w, |o| o.in_margin))),
        ],
        false,
        None,
    )?;

    end_position_scatter(&scatter_area, episodes, horizon, f_min, f_max, safe_min, safe_max)?;

    root.present()?;
    Ok(())
}

/// End frequency of every oscillator (every n-th episode), on a log-frequency axis.
/// Targets are drawn as black lines, the margin bounds as grey lines.
fn end_position_scatter(
    area: &Area,
    episodes: &[EpisodeLogger],
    horizon: f64,
    f_min: f64,
    f_max: f64,
    safe_min: f64,
    safe_max: f64,
) -> PlotResult {
    let k = episodes[0].end_freqs.len().max(1);
    let every = ((episodes.len() * k) / MAX_SCATTER_POINTS).max(1);
    let x_max = episodes.len() as f64 * horizon;

    let mut chart = ChartBuilder::on(area)
        .caption(
            format!("End frequency of each oscillator (every {every}. episode); black = targets, grey = margin"),
            ("sans-serif", 18),
        )
        .margin(12)
        .x_label_area_size(30)
        .y_label_area_size(60)
        .build_cartesian_2d(0.0..x_max, (f_min * 0.95..f_max * 1.05).log_scale())?;
    chart
        .configure_mesh()
        .x_label_formatter(&|v| format_steps(*v))
        .y_label_formatter(&|v| format_log_label(*v))
        .y_desc("Hz")
        .light_line_style(BLACK.mix(0.04))
        .draw()?;

    for bound in [safe_min, safe_max] {
        if bound > f_min && bound < f_max {
            chart.draw_series(LineSeries::new(vec![(0.0, bound), (x_max, bound)], BLACK.mix(0.25).stroke_width(1)))?;
        }
    }
    for &t in &episodes[0].target_freq {
        chart.draw_series(LineSeries::new(vec![(0.0, t as f64), (x_max, t as f64)], BLACK.mix(0.7).stroke_width(1)))?;
    }

    let points = episodes.iter().enumerate().step_by(every).flat_map(|(i, e)| {
        let mut ends: Vec<f64> = e.end_freqs.iter().map(|&f| f as f64).collect();
        ends.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let x = (i + 1) as f64 * horizon;
        ends.into_iter().enumerate().map(move |(j, f)| (x, f, j))
    });
    chart.draw_series(points.map(|(x, f, j)| Circle::new((x, f), 1, COLORS[j % COLORS.len()].mix(0.45).filled())))?;
    Ok(())
}

// =========================================================================
// Helpers
// =========================================================================

/// One chart with one line per series. `log_y` uses a logarithmic y-axis;
/// `y_fixed` overrides the automatic y-range.
fn line_panel(
    area: &Area,
    title: &str,
    x: &[f64],
    series: &[(&str, Vec<f64>)],
    log_y: bool,
    y_fixed: Option<(f64, f64)>,
) -> PlotResult {
    let values: Vec<f64> = series.iter().flat_map(|(_, v)| v.iter().copied()).filter(|v| v.is_finite()).collect();
    if values.is_empty() || x.is_empty() {
        return Ok(());
    }
    let x_max = x.last().copied().unwrap_or(1.0).max(1.0);
    let (y_lo, y_hi) = y_fixed.unwrap_or_else(|| y_bounds(&values, log_y));

    let mut builder = ChartBuilder::on(area);
    builder
        .caption(title, ("sans-serif", 18))
        .margin(12)
        .x_label_area_size(30)
        .y_label_area_size(60);

    // Linear and logarithmic charts have different types, so each gets its own branch.
    if log_y {
        let mut chart = builder.build_cartesian_2d(0.0..x_max, (y_lo..y_hi).log_scale())?;
        chart
            .configure_mesh()
            .x_label_formatter(&|v| format_steps(*v))
            .y_label_formatter(&|v| format_log_label(*v))
            .light_line_style(BLACK.mix(0.04))
            .draw()?;
        for (i, (name, v)) in series.iter().enumerate() {
            let c = COLORS[i % COLORS.len()];
            let pts = x.iter().zip(v).filter(|(_, y)| y.is_finite() && **y > 0.0).map(|(a, b)| (*a, *b));
            chart
                .draw_series(LineSeries::new(pts, c.stroke_width(1)))?
                .label(*name)
                .legend(move |(lx, ly)| PathElement::new(vec![(lx, ly), (lx + 18, ly)], c.stroke_width(2)));
        }
        if series.len() > 1 {
            chart
                .configure_series_labels()
                .position(SeriesLabelPosition::UpperRight)
                .background_style(WHITE.mix(0.85))
                .border_style(BLACK.mix(0.3))
                .draw()?;
        }
    } else {
        let mut chart = builder.build_cartesian_2d(0.0..x_max, y_lo..y_hi)?;
        chart
            .configure_mesh()
            .x_label_formatter(&|v| format_steps(*v))
            .y_label_formatter(&|v| format_value(*v))
            .light_line_style(BLACK.mix(0.04))
            .draw()?;
        for (i, (name, v)) in series.iter().enumerate() {
            let c = COLORS[i % COLORS.len()];
            let pts = x.iter().zip(v).filter(|(_, y)| y.is_finite()).map(|(a, b)| (*a, *b));
            chart
                .draw_series(LineSeries::new(pts, c.stroke_width(1)))?
                .label(*name)
                .legend(move |(lx, ly)| PathElement::new(vec![(lx, ly), (lx + 18, ly)], c.stroke_width(2)));
        }
        if series.len() > 1 {
            chart
                .configure_series_labels()
                .position(SeriesLabelPosition::UpperRight)
                .background_style(WHITE.mix(0.85))
                .border_style(BLACK.mix(0.3))
                .draw()?;
        }
    }
    Ok(())
}

fn y_bounds(values: &[f64], log_y: bool) -> (f64, f64) {
    if log_y {
        let positive: Vec<f64> = values.iter().copied().filter(|v| *v > 0.0).collect();
        if positive.is_empty() {
            return (1e-3, 1.0);
        }
        let lo = positive.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = positive.iter().copied().fold(0.0, f64::max);
        (lo * 0.8, hi * 1.25)
    } else {
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if (hi - lo).abs() < 1e-12 {
            (lo - 1.0, hi + 1.0)
        } else {
            let pad = (hi - lo) * 0.05;
            (lo - pad, hi + pad)
        }
    }
}

/// Windows of `width` episodes, advancing by a quarter window; the last window always ends at `n`.
fn sliding_windows(n: usize, width: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let width = width.clamp(1, n);
    let stride = (width / 4).max(1);
    let mut windows = Vec::new();
    let mut end = width;
    while end <= n {
        windows.push((end - width, end));
        end += stride;
    }
    if windows.last().map(|w| w.1) != Some(n) {
        windows.push((n - width, n));
    }
    windows
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn mean_of(window: &[EpisodeOutcome], f: impl Fn(&EpisodeOutcome) -> f64) -> f64 {
    window.iter().map(f).sum::<f64>() / window.len() as f64
}

/// Axis labels for environment steps: 250k, 1.5M, ...
fn format_steps(v: f64) -> String {
    if v >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if v >= 1e3 {
        format!("{:.0}k", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}

/// Log axes get a label at every sub-decade tick; only keep 1, 2 and 5 times a power of ten.
fn format_log_label(v: f64) -> String {
    if v <= 0.0 {
        return String::new();
    }
    let mantissa = v / 10f64.powf(v.log10().floor());
    if [1.0, 2.0, 5.0, 10.0].iter().any(|m| (mantissa - m).abs() < 1e-6) {
        format_value(v)
    } else {
        String::new()
    }
}

fn format_value(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".to_string()
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 1.0 {
        format!("{v:.1}")
    } else if a >= 0.01 {
        format!("{v:.2}")
    } else {
        format!("{v:.0e}")
    }
}
