use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

use jepa::{Context, Model};

fn sample_dir() -> PathBuf {
    if let Ok(dir) = env::var("JEPA_SAMPLE_DIR") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/sample")
}

fn read_f32_le(dir: &Path, name: &str) -> Vec<f32> {
    let path = dir.join(format!("{name}.bin"));
    let bytes = fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "failed to read fixture {}: {e} (generate fixtures in build/sample first)",
            path.display()
        )
    });
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(
        !chunks.is_empty() && rem.is_empty(),
        "invalid f32 fixture size for {}: {} bytes",
        path.display(),
        bytes.len()
    );
    chunks.iter().copied().map(f32::from_le_bytes).collect()
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch (actual {}, expected {})",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite(),
            "{label}: non-finite actual value at {i}: {a}"
        );
        assert!(
            e.is_finite(),
            "{label}: non-finite reference value at {i}: {e}"
        );
        let diff = (a - e).abs();
        let tol = 1e-4_f32 + 1e-4_f32 * e.abs();
        assert!(
            diff <= tol,
            "{label}: mismatch at {i}: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

fn argmin(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx)
        .expect("non-empty slice")
}

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}

#[test]
fn trait_bounds_hold() {
    assert_send::<Model>();
    assert_sync::<Model>();
    assert_send::<Context<'_>>();
}

#[test]
fn world_model_parity_against_sample_fixtures() {
    let dir = sample_dir();
    let model = Model::load(dir.join("model.gguf")).expect("load build/sample/model.gguf");
    let cfg = model.config();
    assert_eq!(cfg.image_size, 16);
    assert_eq!(cfg.patch_size, 4);
    assert_eq!(cfg.dim, 32);
    assert_eq!(cfg.depth, 2);
    assert_eq!(cfg.heads, 4);
    assert_eq!(cfg.cls, 1);
    assert_eq!(cfg.action_dim, 2);
    assert_eq!(cfg.history, 3);
    assert_eq!(cfg.pred_depth, 2);
    assert_eq!(cfg.pred_heads, 2);
    assert_eq!(model.frames(), 1);

    let mut ctx = Context::new(&model, "CPU", 2).expect("create CPU context");
    assert!(std::ptr::eq(ctx.model(), &model));
    assert_eq!(ctx.config(), cfg);
    assert_eq!(ctx.frames(), 1);

    let d = cfg.dim as usize;
    let a = cfg.action_dim as usize;
    let frame_elems =
        3 * model.frames() as usize * cfg.image_size as usize * cfg.image_size as usize;

    let pixels = read_f32_le(&dir, "pixels");
    let states = read_f32_le(&dir, "states");
    let actions = read_f32_le(&dir, "actions");
    let trajectory = read_f32_le(&dir, "trajectory");
    let candidates = read_f32_le(&dir, "candidates");
    let scores = read_f32_le(&dir, "scores");
    let short_ref = read_f32_le(&dir, "short");

    assert_eq!(states.len(), 4 * d);
    assert_eq!(actions.len(), 10 * a);
    assert_eq!(candidates.len(), 5 * 8 * a);
    assert_eq!(scores.len(), 5);

    // Encode full batch [4, 3, 1, 16, 16] -> [4, 32]
    let encoded = ctx.encode(&pixels).expect("encode batch");
    assert_close("encode", &encoded, &states);

    let mut encoded_into = vec![0.0_f32; states.len()];
    ctx.encode_into(&pixels, &mut encoded_into)
        .expect("encode_into batch");
    assert_eq!(encoded_into, encoded, "encode_into should match encode");

    // Encode single image [1, 3, 1, 16, 16] -> [1, 32]
    let single = ctx
        .encode(&pixels[..frame_elems])
        .expect("encode single frame");
    assert_close("encode single", &single, &states[..d]);

    // Rollout with H = 3, K = 8 -> [11, 32]
    let initial = &states[..3 * d];
    let path = ctx.rollout(initial, &actions).expect("rollout H=3");
    assert_close("rollout H=3", &path, &trajectory);
    assert_eq!(
        &path[..3 * d],
        initial,
        "rollout must preserve initial history"
    );

    let mut path_into = vec![0.0_f32; trajectory.len()];
    ctx.rollout_into(initial, &actions, &mut path_into)
        .expect("rollout_into H=3");
    assert_eq!(path_into, path, "rollout_into should match rollout");

    // Rollout with short history H = 1, K = 8 -> [9, 32]
    let short_path = ctx
        .rollout(&states[..d], &actions[..8 * a])
        .expect("rollout H=1");
    assert_close("rollout H=1", &short_path, &short_ref);

    // Score 5 candidates of horizon K = 8
    let past = &actions[..2 * a];
    let goal = &states[3 * d..4 * d];
    let costs = ctx
        .score(initial, past, &candidates, goal, 8)
        .expect("score H=3");
    assert_close("score", &costs, &scores);
    assert_eq!(
        argmin(&costs),
        argmin(&scores),
        "best candidate index must match reference"
    );

    let mut costs_into = vec![0.0_f32; scores.len()];
    ctx.score_into(initial, past, &candidates, goal, &mut costs_into)
        .expect("score_into H=3");
    assert_eq!(costs_into, costs, "score_into should match score");

    // Batch score matches serial rollouts for both H = 1 (empty past) and H = 3.
    for h in [1usize, 3usize] {
        let seed = &states[..h * d];
        let prior = &actions[..(h - 1) * a];
        let mut serial = Vec::with_capacity(scores.len());
        for i in 0..scores.len() {
            let mut full_actions = Vec::with_capacity((h - 1 + 8) * a);
            full_actions.extend_from_slice(prior);
            full_actions.extend_from_slice(&candidates[i * 8 * a..(i + 1) * 8 * a]);
            let traj = ctx.rollout(seed, &full_actions).expect("serial rollout");
            let final_state = &traj[(h + 7) * d..(h + 8) * d];
            let cost: f32 = final_state
                .iter()
                .zip(goal.iter())
                .map(|(&s, &g)| {
                    let delta = s - g;
                    delta * delta
                })
                .sum();
            serial.push(cost);
        }
        let batched = ctx
            .score(seed, prior, &candidates, goal, 8)
            .expect("batched score");
        assert_close(&format!("batch vs serial H={h}"), &batched, &serial);
    }

    // Reversed & duplicated candidates (S = 20 crosses CPU BLAS dispatch threshold).
    let mut many = Vec::with_capacity(20 * 8 * a);
    let mut expected_many = Vec::with_capacity(20);
    for i in 0..20 {
        let j = 4 - (i % 5);
        many.extend_from_slice(&candidates[j * 8 * a..(j + 1) * 8 * a]);
        expected_many.push(scores[j]);
    }
    let repeated = ctx
        .score(initial, past, &many, goal, 8)
        .expect("score repeated candidates");
    assert_close("repeated candidates", &repeated, &expected_many);

    // Determinism across repeated calls and concurrent contexts borrowing one Model.
    let encoded_repeat = ctx.encode(&pixels).expect("repeat encode");
    let path_repeat = ctx.rollout(initial, &actions).expect("repeat rollout");
    let costs_repeat = ctx
        .score(initial, past, &candidates, goal, 8)
        .expect("repeat score");
    assert_eq!(encoded_repeat, encoded);
    assert_eq!(path_repeat, path);
    assert_eq!(costs_repeat, costs);

    let (other_encoded, other_costs) = thread::scope(|scope| {
        let handle = scope.spawn(|| {
            let mut other = model.context("CPU", 1).expect("second context");
            let e = other.encode(&pixels).expect("other encode");
            let c = other
                .score(initial, past, &candidates, goal, 8)
                .expect("other score");
            (e, c)
        });
        handle.join().expect("worker thread panicked")
    });
    assert_close("second context encode", &other_encoded, &states);
    assert_close("second context score", &other_costs, &scores);
}

#[test]
fn encoder_and_video_fixtures_respect_model_frames() {
    let root = sample_dir();
    let cases = [
        ("ijepa", 1u32, 0u32),
        ("lejepa", 1u32, 1u32),
        ("vjepa", 4u32, 0u32),
        ("vjepa2", 4u32, 0u32),
    ];

    for (name, expected_frames, expected_cls) in cases {
        let dir = root.join(name);
        let model_path = dir.join("model.gguf");
        if !model_path.exists() {
            continue;
        }
        let model = Model::load(&model_path).unwrap_or_else(|e| panic!("load {name}: {e}"));
        let cfg = model.config();
        assert_eq!(model.frames(), expected_frames, "{name}: frames mismatch");
        assert_eq!(cfg.cls, expected_cls, "{name}: cls mismatch");
        assert_eq!(cfg.action_dim, 0, "{name}: expected encoder-only model");

        let pixels = read_f32_le(&dir, "pixels");
        let states = read_f32_le(&dir, "states");
        let mut ctx = Context::new(&model, "CPU", 2).unwrap_or_else(|e| panic!("ctx {name}: {e}"));

        let encoded = ctx
            .encode(&pixels)
            .unwrap_or_else(|e| panic!("encode {name}: {e}"));
        assert_close(name, &encoded, &states);

        let clip_elems =
            3 * model.frames() as usize * cfg.image_size as usize * cfg.image_size as usize;
        let single = ctx
            .encode(&pixels[..clip_elems])
            .unwrap_or_else(|e| panic!("encode single {name}: {e}"));
        assert_close(
            &format!("{name} single"),
            &single,
            &states[..cfg.dim as usize],
        );

        // Video models (frames > 1) must reject a single-frame slice.
        if expected_frames > 1 {
            let one_frame = 3 * cfg.image_size as usize * cfg.image_size as usize;
            assert!(
                ctx.encode(&pixels[..one_frame]).is_err(),
                "{name}: accepted single frame instead of {expected_frames}-frame clip"
            );
        }

        // Encoder-only models must reject rollout and score.
        let dummy_state = vec![0.0_f32; cfg.dim as usize];
        assert!(
            ctx.rollout(&dummy_state, &[0.0]).is_err(),
            "{name}: rollout should fail on encoder-only model"
        );
        assert!(
            ctx.score(&dummy_state, &[], &[0.0], &dummy_state, 1)
                .is_err(),
            "{name}: score should fail on encoder-only model"
        );
    }
}

#[test]
fn c_errors_and_shape_checks() {
    // Model load error paths (both Rust-side and C-side).
    assert!(Model::load("").is_err());
    assert!(Model::load("bad\0path.gguf").is_err());
    let missing_err = Model::load(sample_dir().join("does-not-exist.gguf")).unwrap_err();
    assert_ne!(missing_err.code, 0);
    assert!(!missing_err.message.is_empty());
    assert_ne!(missing_err.message, "unknown jepa error");

    let dir = sample_dir();
    let model = Model::load(dir.join("model.gguf")).expect("load model");
    let cfg = model.config();
    let d = cfg.dim as usize;
    let a = cfg.action_dim as usize;

    // Context::new error paths (Rust validation + C backend/parameter errors).
    assert!(Context::new(&model, "", 1).is_err());
    assert!(Context::new(&model, "CPU\0", 1).is_err());
    assert!(Context::new(&model, "CPU", 0).is_err());
    assert!(Context::new(&model, "CPU", usize::MAX).is_err());
    let bad_dev = Context::new(&model, "NO_SUCH_JEPA_DEVICE", 1).unwrap_err();
    assert_ne!(bad_dev.code, 0);
    assert!(!bad_dev.message.is_empty());
    assert_ne!(bad_dev.message, "unknown jepa error");
    let too_many_threads = Context::new(&model, "CPU", 100_000).unwrap_err();
    assert_ne!(too_many_threads.code, 0);
    assert!(!too_many_threads.message.is_empty());
    assert_ne!(too_many_threads.message, "unknown jepa error");

    let mut ctx = Context::new(&model, "CPU", 1).expect("create context");
    let pixels = read_f32_le(&dir, "pixels");
    let states = read_f32_le(&dir, "states");
    let actions = read_f32_le(&dir, "actions");
    let candidates = read_f32_le(&dir, "candidates");

    // Encode shape checks.
    assert!(ctx.encode(&[]).is_err());
    assert!(ctx.encode(&pixels[..pixels.len() - 1]).is_err());
    let mut wrong_states = vec![0.0_f32; states.len() - 1];
    assert!(ctx.encode_into(&pixels, &mut wrong_states).is_err());

    // Rollout shape checks.
    let initial = &states[..3 * d];
    assert!(ctx.rollout(&[], &actions).is_err());
    assert!(ctx.rollout(&states[..d - 1], &actions).is_err());
    assert!(ctx.rollout(&states, &actions).is_err()); // H = 4 > history = 3
    assert!(ctx.rollout(initial, &actions[..2 * a]).is_err()); // K = 0
    assert!(ctx.rollout(initial, &actions[..actions.len() - 1]).is_err());
    let mut wrong_traj = vec![0.0_f32; 10 * d];
    assert!(ctx
        .rollout_into(initial, &actions, &mut wrong_traj)
        .is_err());

    // Score shape checks.
    let past = &actions[..2 * a];
    let goal = &states[3 * d..4 * d];
    assert!(ctx.score(&[], &[], &candidates, goal, 8).is_err());
    assert!(ctx.score(&states, past, &candidates, goal, 8).is_err()); // H = 4 > 3
    assert!(ctx.score(initial, &[], &candidates, goal, 8).is_err()); // missing past for H = 3
    assert!(ctx.score(&states[..d], past, &candidates, goal, 8).is_err()); // non-empty past for H = 1
    assert!(ctx
        .score(initial, past, &candidates, &goal[..d - 1], 8)
        .is_err());
    assert!(ctx.score(initial, past, &candidates, goal, 0).is_err());
    assert!(ctx.score(initial, past, &[], goal, 8).is_err());
    assert!(ctx
        .score(initial, past, &candidates[..candidates.len() - 1], goal, 8)
        .is_err());
    assert!(ctx.score(initial, past, &candidates, goal, 7).is_err()); // 80 % 14 != 0

    let mut empty_costs = [];
    assert!(ctx
        .score_into(initial, past, &candidates, goal, &mut empty_costs)
        .is_err());
    let mut wrong_costs = vec![0.0_f32; 7]; // 80 % (7 * 2) != 0
    assert!(ctx
        .score_into(initial, past, &candidates, goal, &mut wrong_costs)
        .is_err());
}
