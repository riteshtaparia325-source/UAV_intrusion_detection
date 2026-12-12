# Git Push Guide — UAV Edge-AI IDS

Quick reference for committing and pushing future changes in `/home/ritesh/uav_ids_ws` to `git@github.com:riteshtaparia325-source/UAV_intrusion_detection.git`.

---

## 1. Check What Changed

```bash
cd /home/ritesh/uav_ids_ws
git status
```

- Review modified and untracked files.
- Confirm `ml_env/`, `build/`, `install/`, `log/`, `__pycache__/`, and `ml_ids/processed_data.pt` do **not** appear (they are excluded by `.gitignore`).

---

## 2. Review Your Diff (Optional)

```bash
git diff
```

---

## 3. Stage Changes

Stage specific files or directories (recommended):

```bash
git add <path/to/file_or_dir>
```

Or stage all tracked/new non-ignored files:

```bash
git add .
```

Verify what is staged:

```bash
git status
```

---

## 4. Commit with a Clear Message

```bash
git commit -m "<type>(<scope>): <short description>"
```

**Examples:**
- `feat(ros2): add mitigation_node failsafe controller`
- `feat(ml): update threshold calibration for Phase 5`
- `fix(ids): handle empty GPS fix during startup`
- `docs: update IEEE manuscript with Phase 5 results`

---

## 5. Push to GitHub (`main`)

```bash
git push origin main
```

*(If you ever work on a feature branch, e.g. `git checkout -b feat/phase5-mitigation`, push it with `git push -u origin feat/phase5-mitigation`.)*

---

## 6. Verify Clean State

```bash
git status
git log -n 3 --oneline
```

---

## Troubleshooting

- **Remote is using HTTPS instead of SSH:**
  ```bash
  git remote -v
  git remote set-url origin git@github.com:riteshtaparia325-source/UAV_intrusion_detection.git
  ```
- **Accidentally staged a large/ignored file before committing:**
  ```bash
  git reset HEAD <file>
  ```
- **Pull latest changes before pushing (if edited elsewhere):**
  ```bash
  git pull --rebase origin main
  ```
