# Phase 2 (opt-in; the dashboard is unchanged)

Box corrections: boxfix.py (`boxfix.apply()`). evaluate.py, check_older.py, margin_sweep.py.

## Annotation workflow
1. `python phase2/prepare_annotation.py` already ran. Suggestions are NOT labels.
2. Import annotation/images + suggestions_coco.json into a LOCAL CVAT or Label Studio.
3. Follow ../benchmark_white/PLAN.md. Check every outline and every gap, not only flagged ones.
4. Export YOLO segmentation .txt files into annotation/reviewed/ (same stem as the image).
5. In annotation/review_status.csv set status=approved, reviewer, partial_box (yes/no)
   and hidden_count; add a mismatch_reason column if a count truly differs.
6. `python phase2/verify_annotations.py` must pass for all images.
7. Copy the project to a GPU machine: `python phase2/train_gpu.py`, then add `--go`.
   build_dataset.py writes phase2/dataset/data.yaml with that machine's paths.
