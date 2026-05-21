# GitHub Setup — Step by Step

This guide is for **Jeff** (project lead) to push the repo for the first time, AND for **teammates** to clone it afterward.

---

## Part 1 — For Jeff (one time, to publish the repo)

### Prerequisites

- Git installed. Check by running in PowerShell: `git --version`. If it says "not recognized", install from https://git-scm.com/download/win.
- A GitHub account.

### Step 1 — Create an empty repo on GitHub

1. Go to https://github.com/new (sign in if needed).
2. **Repository name:** `drought-prediction-team2` (or whatever you like).
3. **Privacy:** Choose **Private** (so other teams can't see our work).
4. **Do NOT** check "Add a README" or "Add .gitignore" — we already have those locally.
5. Click **Create repository**.
6. On the next page, copy the URL — it will look like:
   `https://github.com/YOUR_USERNAME/drought-prediction-team2.git`

### Step 2 — Initialize git in the solution folder

Open PowerShell and run these commands one by one (replace the URL in the last command with yours from Step 1):

```powershell
cd "C:\Users\Jeff\Downloads\Data Mining Final Project Group\solution"

git init
git add .gitignore
git commit -m "Add .gitignore"

git add .
git commit -m "Initial commit: V1-V11 source, run logs, docs, task tracks"

git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/drought-prediction-team2.git
git push -u origin main
```

When prompted to authenticate, log in with your GitHub account in the browser window that pops up.

> **If git push fails with "file too large":** something snuck through .gitignore. Check what's staged with `git status` and add the offending file or pattern to `.gitignore`, then `git rm --cached <file>` to unstage it, recommit, and push again.

### Step 3 — Invite your teammates

On the GitHub repo page:

1. Click **Settings** (top menu of the repo, not your profile settings).
2. Click **Collaborators** on the left.
3. Click **Add people**, enter their GitHub usernames or emails.
4. They'll get an invite to accept.

### Step 4 — Share the URL with the team

Send teammates:
- The repo URL: `https://github.com/YOUR_USERNAME/drought-prediction-team2`
- A pointer to read **WORKFLOW.md → FOR_TEAMMATES.md → pick a TRACK** in that order.

---

## Part 2 — For Teammates (clone & set up)

### Step 1 — Accept the GitHub invite

Check your email (or https://github.com/notifications) for an invitation from Jeff. Click **Accept**.

### Step 2 — Install Git

Download from https://git-scm.com/download/win (Windows) and install with defaults.

Verify: open PowerShell and run `git --version`.

### Step 3 — Clone the repo

Pick a folder where you want the project to live. For example, your Desktop or Downloads:

```powershell
cd "C:\Users\YourName\Downloads"
git clone https://github.com/JEFFS_USERNAME/drought-prediction-team2.git
cd drought-prediction-team2
```

### Step 4 — Get the data files from Kaggle

The training data is **not in git** (it's too large). You need to download it manually.

1. Go to the Kaggle competition page for our project (Jeff will share the link).
2. Download `train.csv` and `test.csv`.
3. Create a `data/` folder inside the cloned repo and put the files there:

```
drought-prediction-team2/
├── data/
│   ├── train.csv        ← put it here
│   └── test.csv         ← and here
├── main_v10.py
└── ...
```

### Step 5 — Install Python dependencies

```powershell
pip install -r requirements.txt
```

You may also need:

```powershell
pip install lightgbm catboost xgboost python-docx python-pptx
```

### Step 6 — Verify your setup works

Run the V10 smoke test (this is the FAST sanity check — finishes in a minute or two):

```powershell
python smoke_test_v6.py
```

If it prints "wrote submission_smoke.csv" and no errors, your environment is good to go.

### Step 7 — Open the repo in your editor

If you use VS Code:

```powershell
code .
```

Or open the folder manually in your editor of choice.

### Step 8 — Read the docs in order

1. **WORKFLOW.md** — project history (15 min read)
2. **FOR_TEAMMATES.md** — file inventory (5 min read)
3. **TASKS/TRACK_A.md, TRACK_B.md, TRACK_C.md** — pick one (5 min each)

### Step 9 — Hand your chosen track to your Claude Code session

Each TRACK file is **self-contained** — it's designed so you can literally paste its contents (or upload the file) into a fresh Claude Code session and start working without needing Jeff to fill in context. Add this opening prompt:

> "I'm a teammate on the drought severity prediction project. Here's my track brief. Please read it, then read WORKFLOW.md and FOR_TEAMMATES.md in the same folder for full context. Then start working on the track."

---

## Daily workflow once everything is set up

```powershell
# Pull the latest changes before you start working
git pull

# ... do your work, edit files ...

# When you have something worth saving
git add path/to/your/changed/file.py
git commit -m "Short description of what you did"

# Optional: push to share with the team
git push
```

### Working on a branch (recommended for big experiments)

```powershell
# Create a new branch for your work
git checkout -b track-A-yourname

# ... work on it, commit as usual ...

# When ready, push the branch
git push -u origin track-A-yourname

# Then open a pull request on GitHub for the team to review
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `git push` says "file too large" | Add the file to `.gitignore`, then `git rm --cached <file>`, commit, push again |
| `git pull` says "merge conflict" | Talk to the teammate who edited the same file — git is asking you to manually resolve overlapping changes |
| `python main_v10.py` says "FileNotFoundError: data/train.csv" | You forgot Step 4 — get the data from Kaggle |
| `import lightgbm` fails | `pip install lightgbm` |
| CatBoost / XGBoost crashes | `pip install --upgrade catboost xgboost` |
| You committed something sensitive by accident | Tell the team immediately. `git revert <commit>` undoes a commit but leaves history. For passwords/keys, you may need `git filter-branch` — ask before doing anything destructive. |
