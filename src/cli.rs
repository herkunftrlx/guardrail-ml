#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputSource {
    Stdin,
    File(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Score {
        input: InputSource,
        model_path: Option<String>,
        threshold: u8,
    },
    Bench {
        model_path: Option<String>,
        iters: usize,
    },
    Verify {
        fixtures_path: String,
        model_path: Option<String>,
    },
    Help,
}

pub fn usage_text() -> &'static str {
    "Usage:
  guardrail-ml score [FILE|-] [--model PATH] [--threshold 50]
  guardrail-ml bench [--model PATH] [--iters 5000]
  guardrail-ml verify [FIXTURES_JSON] [--model PATH]
  guardrail-ml help"
}

fn next_value<I: Iterator<Item = String>>(iter: &mut I, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_threshold(raw: &str) -> Result<u8, String> {
    let val = raw
        .parse::<u8>()
        .map_err(|_| format!("invalid threshold '{raw}' (expected 0..=100)"))?;
    if val > 100 {
        return Err(format!("threshold {val} out of range (expected 0..=100)"));
    }
    Ok(val)
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Command, String> {
    let mut iter = args.into_iter();
    let _bin = iter.next();

    let Some(sub) = iter.next() else {
        return Ok(Command::Help);
    };

    match sub.as_str() {
        "help" | "-h" | "--help" => Ok(Command::Help),
        "score" => {
            let mut input = InputSource::Stdin;
            let mut saw_input = false;
            let mut model_path = None;
            let mut threshold = 50u8;
            while let Some(arg) = iter.next() {
                if arg == "--model" {
                    model_path = Some(next_value(&mut iter, "--model")?);
                } else if arg == "--threshold" {
                    threshold = parse_threshold(&next_value(&mut iter, "--threshold")?)?;
                } else if arg == "-" && !saw_input {
                    input = InputSource::Stdin;
                    saw_input = true;
                } else if !arg.starts_with('-') && !saw_input {
                    input = InputSource::File(arg);
                    saw_input = true;
                } else {
                    return Err(format!("unexpected argument '{arg}' for score"));
                }
            }
            Ok(Command::Score {
                input,
                model_path,
                threshold,
            })
        }
        "bench" => {
            let mut model_path = None;
            let mut iters = 5000usize;
            while let Some(arg) = iter.next() {
                if arg == "--model" {
                    model_path = Some(next_value(&mut iter, "--model")?);
                } else if arg == "--iters" {
                    let raw = next_value(&mut iter, "--iters")?;
                    iters = raw
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --iters '{raw}'"))?;
                    if iters == 0 {
                        return Err(String::from("--iters must be >= 1"));
                    }
                } else {
                    return Err(format!("unexpected argument '{arg}' for bench"));
                }
            }
            Ok(Command::Bench { model_path, iters })
        }
        "verify" => {
            let mut fixtures_path = String::from("model/parity_fixtures.json");
            let mut saw_path = false;
            let mut model_path = None;
            while let Some(arg) = iter.next() {
                if arg == "--model" {
                    model_path = Some(next_value(&mut iter, "--model")?);
                } else if !arg.starts_with('-') && !saw_path {
                    fixtures_path = arg;
                    saw_path = true;
                } else {
                    return Err(format!("unexpected argument '{arg}' for verify"));
                }
            }
            Ok(Command::Verify {
                fixtures_path,
                model_path,
            })
        }
        other => Err(format!("unknown subcommand '{other}'\n\n{}", usage_text())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|i| (*i).to_string()).collect()
    }

    #[test]
    fn parses_score_bench_verify_and_help() {
        assert_eq!(parse_args(s(&["guardrail-ml"])).unwrap(), Command::Help);
        assert_eq!(
            parse_args(s(&["guardrail-ml", "score", "-", "--threshold", "60"])).unwrap(),
            Command::Score {
                input: InputSource::Stdin,
                model_path: None,
                threshold: 60,
            }
        );
        assert_eq!(
            parse_args(s(&["guardrail-ml", "bench", "--iters", "2000"])).unwrap(),
            Command::Bench {
                model_path: None,
                iters: 2000,
            }
        );
        assert_eq!(
            parse_args(s(&["guardrail-ml", "verify", "fx.json"])).unwrap(),
            Command::Verify {
                fixtures_path: String::from("fx.json"),
                model_path: None,
            }
        );
    }
}
