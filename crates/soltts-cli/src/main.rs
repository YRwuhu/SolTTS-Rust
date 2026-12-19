//! Binary entry point for `sol-cli`.

use std::process::ExitCode;

use soltts_cli::app::{self, App};
use soltts_cli::args::{parse_args, usage_text};
use soltts_cli::error::{CliError, EXIT_CANCELLED, EXIT_OK};
use soltts_cli::format::{print_banner, print_error};

fn main() -> ExitCode {
    configure_console();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(err) => {
            print_banner();
            print_error(&err.message);
            eprintln!("\nRun with --help for usage.");
            return ExitCode::from(err.exit_code() as u8);
        }
    };

    let stdout_pcm = parsed.output_path.as_deref() == Some("-");
    if stdout_pcm {
        // Keep stdout clean for raw PCM: send the banner to stderr.
        eprintln!("SolTTS CLI v{}", env!("CARGO_PKG_VERSION"));
    } else {
        print_banner();
    }

    if parsed.help {
        print!("{}", usage_text());
        return ExitCode::from(EXIT_OK as u8);
    }

    let code = match run(parsed, stdout_pcm) {
        Ok(code) => code,
        Err(err) => {
            if err.exit_code() == EXIT_CANCELLED {
                eprintln!("{}", soltts_cli::format::cancelled_message("Operation"));
            } else if !err.message.is_empty() {
                print_error(&err.message);
            }
            err.exit_code()
        }
    };
    ExitCode::from(code.clamp(0, 255) as u8)
}

fn run(parsed: soltts_cli::args::CliArgs, stdout_pcm: bool) -> Result<i32, CliError> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("soltts-cli")
        .build()
        .map_err(|err| CliError::runtime(format!("failed to start async runtime: {err}")))?;

    runtime.block_on(async move {
        let text = parsed.text();
        let mut app = App::new(&parsed, stdout_pcm).await?;

        match text {
            Some(text) => app::run_one_shot(&mut app, &text).await,
            None => {
                if stdout_pcm {
                    return Err(CliError::usage(
                        "`-o -` (raw PCM on stdout) requires text in one-shot mode",
                    ));
                }
                // Legacy CLI prints the short usage hint before entering the
                // interactive loop.
                println!("\nUsage: sol-cli [options] [text]");
                println!("Run `sol-cli --help` for the full option and command list.\n");
                app.run_interactive().await
            }
        }
    })
}

/// Configure UTF-8 console input/output so Chinese and Japanese text works on
/// Windows consoles.
fn configure_console() {
    #[cfg(windows)]
    {
        extern "system" {
            fn SetConsoleOutputCP(code_page: u32) -> i32;
            fn SetConsoleCP(code_page: u32) -> i32;
        }
        const CP_UTF8: u32 = 65001;
        unsafe {
            SetConsoleOutputCP(CP_UTF8);
            SetConsoleCP(CP_UTF8);
        }
    }
}
