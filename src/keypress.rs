use std::io::{IsTerminal, Read};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

/// Waits for the spacebar, without needing Enter. Returns false if `stop` was set instead, so
/// Ctrl-C can still abort. If input isn't a terminal, nobody can press anything, so it carries on.
pub fn wait_for_spacebar(prompt: &str, stop: &AtomicBool) -> std::io::Result<bool> {
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        return Ok(true);
    }
    println!("\n{prompt}\n");
    let _terminal = SingleKeyMode::start(stdin.as_raw_fd())?;
    let mut input = stdin.lock();
    Ok(wait_until_space(
        || {
            let mut byte = [0_u8; 1];
            // Returns nothing after a tenth of a second without a key, so `stop` gets looked at
            match input.read(&mut byte) {
                Ok(1) => Some(byte[0]),
                _ => None,
            }
        },
        stop,
    ))
}

fn wait_until_space(mut next_key: impl FnMut() -> Option<u8>, stop: &AtomicBool) -> bool {
    while !stop.load(Ordering::SeqCst) {
        if next_key() == Some(b' ') {
            return true;
        }
    }
    false
}

/// Hands over single key presses, without echoing them. Ctrl-C keeps working as usual, and the
/// terminal's settings are put back on the way out, even after an error.
struct SingleKeyMode {
    fd: i32,
    original: libc::termios,
}

impl SingleKeyMode {
    fn start(fd: i32) -> std::io::Result<Self> {
        // SAFETY: an all-zero termios is valid, and tcgetattr fills it in before it's used.
        // These calls only touch that struct and the terminal behind `fd`, which stays open.
        unsafe {
            let mut original: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(fd, &mut original) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let mut settings = original;
            settings.c_lflag &= !(libc::ICANON | libc::ECHO);
            settings.c_cc[libc::VMIN] = 0;
            settings.c_cc[libc::VTIME] = 1;
            if libc::tcsetattr(fd, libc::TCSANOW, &settings) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // Anything typed before the prompt shouldn't count as the answer
            libc::tcflush(fd, libc::TCIFLUSH);
            Ok(Self { fd, original })
        }
    }
}

impl Drop for SingleKeyMode {
    fn drop(&mut self) {
        // SAFETY: `original` came from tcgetattr on this terminal
        unsafe {
            libc::tcsetattr(self.fd, libc::TCSANOW, &self.original);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_spacebar_starts() {
        let stop = AtomicBool::new(false);
        let mut keys = [None, Some(b'x'), Some(b'\n'), Some(b' '), Some(b'y')].into_iter();
        assert!(wait_until_space(|| keys.next().flatten(), &stop));
        assert_eq!(keys.next(), Some(Some(b'y')), "it stops reading at the spacebar");
    }

    #[test]
    fn a_stop_ends_the_wait() {
        let stop = AtomicBool::new(false);
        let mut waits = 0;
        let started = wait_until_space(
            || {
                waits += 1;
                if waits == 3 {
                    stop.store(true, Ordering::SeqCst);
                }
                None
            },
            &stop,
        );
        assert!(!started);
    }
}
