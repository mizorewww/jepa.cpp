use std::env;
use std::process::ExitCode;

use jepa::Model;

fn main() -> ExitCode {
    let mut args = env::args_os();
    let program = args
        .next()
        .and_then(|s| s.into_string().ok())
        .unwrap_or_else(|| "jepa-smoke".to_string());

    let (Some(model_path), None) = (args.next(), args.next()) else {
        eprintln!("usage: {program} <model.gguf>");
        return ExitCode::from(2);
    };

    let model = match Model::load(&model_path) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let cfg = model.config();
    println!(
        "image_size={} patch_size={} dim={} depth={} heads={} cls={} action_dim={} history={} pred_depth={} pred_heads={}",
        cfg.image_size,
        cfg.patch_size,
        cfg.dim,
        cfg.depth,
        cfg.heads,
        cfg.cls,
        cfg.action_dim,
        cfg.history,
        cfg.pred_depth,
        cfg.pred_heads,
    );

    drop(model);
    ExitCode::SUCCESS
}
