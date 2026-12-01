#!/usr/bin/env bash
# Run the bundled Splat4D demo cases.
#
# Usage:
#   bash scripts/run_demos.sh character    # Demo 1: Dancing low-poly character (Video -> 4D)
#   bash scripts/run_demos.sh creature     # Demo 2: Walking stylized creature (Video -> 4D)
#   bash scripts/run_demos.sh object       # Demo 3: Articulated object motion (Video -> 4D)
#   bash scripts/run_demos.sh fast         # Fast mode demo (~2 min, optical-flow refinement)
#   bash scripts/run_demos.sh all          # Run all three full video-to-4D demos
set -euo pipefail

DEMO="${1:-character}"
PYTHON="${PYTHON:-python}"

run_character() {
    "${PYTHON}" scripts/run_splat4d.py \
        --mode video \
        --input examples/character_dance.mp4 \
        --workspace outputs/demo_character \
        --prompt "low-poly 3d character in dark blue suit and orange tie, clean studio lighting" \
        --max_frames 17 \
        --mv_mode canonical_medoid \
        --num_keyframes 5 \
        --backbone l4gm \
        --inpaint_backend wan_vace \
        --refine_iters 140
}

run_creature() {
    "${PYTHON}" scripts/run_splat4d.py \
        --mode video \
        --input examples/creature_walk.mp4 \
        --workspace outputs/demo_creature \
        --prompt "stylized 3d blue creature walking, clean studio lighting, detailed texture" \
        --max_frames 17 \
        --mv_mode canonical_medoid \
        --num_keyframes 5 \
        --backbone l4gm \
        --inpaint_backend wan_vace \
        --refine_iters 140
}

run_object() {
    "${PYTHON}" scripts/run_splat4d.py \
        --mode video \
        --input examples/object_motion.mp4 \
        --workspace outputs/demo_object \
        --prompt "detailed 3d metallic pistol prop, clean studio lighting, sharp edges" \
        --max_frames 17 \
        --mv_mode canonical_medoid \
        --num_keyframes 5 \
        --backbone l4gm \
        --inpaint_backend wan_vace \
        --refine_iters 140
}

run_fast() {
    "${PYTHON}" scripts/run_splat4d.py \
        --mode video \
        --input examples/character_dance.mp4 \
        --workspace outputs/demo_character_fast \
        --prompt "low-poly 3d character in dark blue suit and orange tie, clean studio lighting" \
        --max_frames 17 \
        --mv_mode canonical_medoid \
        --num_keyframes 3 \
        --backbone l4gm \
        --inpaint_backend temporal_sdedit \
        --refine_iters 100
}

case "${DEMO}" in
    character) run_character ;;
    creature)  run_creature ;;
    object)    run_object ;;
    fast)      run_fast ;;
    all)
        run_character
        run_creature
        run_object
        ;;
    *)
        echo "Unknown demo '${DEMO}'. Choose from: character | creature | object | fast | all"
        exit 1
        ;;
esac
