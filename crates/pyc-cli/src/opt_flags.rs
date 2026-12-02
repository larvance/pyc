//! Shared CLI flag parser for progressive optimization tiers (`--opt-tier=0..3`),
//! composable per-heuristic toggles (`--f*` / `--fno-*`), and compile-time sure-error
//! detection (`--static-errors=off|warn|error`, `--warn-type-errors`, `--strict-types`).

use pyc_codegen::{AotOptions, OptTier, StaticErrorMode};

/// Attempts to consume an optimization or static-error flag at `args[*i]`.
/// Returns `Ok(true)` if handled (advancing `*i` past any value argument), `Ok(false)` if not
/// an optimization flag, or `Err(msg)` on malformed flag value.
pub(crate) fn try_parse_opt_flag(
    opts: &mut AotOptions,
    args: &[String],
    i: &mut usize,
) -> Result<bool, String> {
    let arg = args[*i].as_str();
    match arg {
        "--no-opt" => {
            opts.optimize = false;
            opts.opt_config.apply_tier(OptTier::None);
            Ok(true)
        }
        "--opt-tier" | "--opt" => {
            *i += 1;
            let Some(val) = args.get(*i) else {
                return Err(format!(
                    "{arg} requires a tier (0|1|2|3 or none|default|aggressive|max)"
                ));
            };
            apply_tier_str(opts, val)?;
            Ok(true)
        }
        s if s.starts_with("--opt-tier=") => {
            apply_tier_str(opts, &s["--opt-tier=".len()..])?;
            Ok(true)
        }
        s if s.starts_with("--opt=") => {
            apply_tier_str(opts, &s["--opt=".len()..])?;
            Ok(true)
        }
        "--opt-heuristics" => {
            opts.optimize = true;
            opts.opt_config.apply_tier(OptTier::Aggressive);
            Ok(true)
        }
        "--fglobal-opt" => {
            opts.optimize = true;
            opts.opt_config.global_opt = true;
            Ok(true)
        }
        "--fno-global-opt" => {
            opts.opt_config.global_opt = false;
            Ok(true)
        }
        "--fconst-eval" => {
            opts.optimize = true;
            opts.opt_config.const_eval = true;
            Ok(true)
        }
        "--fno-const-eval" => {
            opts.opt_config.const_eval = false;
            Ok(true)
        }
        "--fcontainer-sroa" => {
            opts.optimize = true;
            opts.opt_config.container_sroa = true;
            Ok(true)
        }
        "--fno-container-sroa" => {
            opts.opt_config.container_sroa = false;
            Ok(true)
        }
        "--ffast-builtins" => {
            opts.optimize = true;
            opts.opt_config.fast_builtins = true;
            Ok(true)
        }
        "--fno-fast-builtins" => {
            opts.opt_config.fast_builtins = false;
            Ok(true)
        }
        "--fclean-codegen" => {
            opts.optimize = true;
            opts.opt_config.clean_codegen = true;
            Ok(true)
        }
        "--fno-clean-codegen" => {
            opts.opt_config.clean_codegen = false;
            Ok(true)
        }
        "--fast-i64" => {
            opts.fast_i64 = true;
            opts.opt_config.fast_i64 = true;
            Ok(true)
        }
        "--fno-fast-i64" => {
            opts.fast_i64 = false;
            opts.opt_config.fast_i64 = false;
            Ok(true)
        }
        "--static-errors" => {
            *i += 1;
            let Some(val) = args.get(*i) else {
                return Err("--static-errors requires off|warn|error".to_owned());
            };
            opts.opt_config.static_errors = StaticErrorMode::parse_str(val)?;
            Ok(true)
        }
        s if s.starts_with("--static-errors=") => {
            opts.opt_config.static_errors =
                StaticErrorMode::parse_str(&s["--static-errors=".len()..])?;
            Ok(true)
        }
        "--warn-type-errors" => {
            opts.opt_config.static_errors = StaticErrorMode::Warn;
            Ok(true)
        }
        "--strict-types" | "--deny-type-errors" => {
            opts.opt_config.static_errors = StaticErrorMode::Error;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn apply_tier_str(opts: &mut AotOptions, val: &str) -> Result<(), String> {
    let tier = OptTier::parse_str(val)?;
    opts.optimize = tier != OptTier::None;
    opts.opt_config.apply_tier(tier);
    opts.fast_i64 = opts.opt_config.fast_i64;
    Ok(())
}
