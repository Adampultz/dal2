use dal2::plotter::plot_log;

pub fn main() {
    let mut args = std::env::args();
    let path = args.nth(1).expect("No input path given");

    plot_log(&path);
}