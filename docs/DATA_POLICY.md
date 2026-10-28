# Data Handling Policy

From the approved proposal (Ethical Considerations): *all DAIS data and materials are strictly
confidential per UW legal terms: accessed only through DAIS-approved infrastructure, never copied to
personal devices, and deleted upon project completion or departure from the group.*

## Rules for this repository

1. **No iCare data on personal machines.** Local development (e.g. a personal laptop) uses only the
   public EPITOME corpus and the hand-written safety set in `data/safety/`.
2. **Nothing under `data/raw`, `data/processed`, `data/icare` or `outputs/` is committed.** These are
   in `.gitignore`. Model generations on iCare prompts count as iCare data.
3. **iCare data access waits for the IRB decision** from Dr. Si and the UW IRB office.
4. **W&B:** use the DAIS workspace only. With `log_completions=True`, GRPO logs sample completions
   *and prompts*, so for iCare runs either use the DAIS-hosted workspace or set `tracking.report_to=none`.
5. **iCare adapter:** add `src/icare_ft/data/icare.py` *on DAIS infrastructure* that writes the same
   files and schema as `data/epitome.py` (`sft_*.jsonl`, `prompts_*.jsonl`), then point
   `data.processed_dir` at it. No other code needs to change.
6. Delete local copies of DAIS-derived artifacts when the project ends.
7. **Cloud sync counts as copying.** The current development checkout is in `~/Documents`, which is
   synced to iCloud, so anything placed in it is uploaded to Apple's servers. That is acceptable for
   public EPITOME data only. Never put iCare data, iCare generations or iCare-trained adapters in an
   iCloud/Dropbox/OneDrive-synced folder. Work with them on DAIS infrastructure.

## Public datasets used
- EPITOME Reddit corpus, Sharma et al. (2020), https://github.com/behavioral-data/Empathy-Mental-Health
  (check its license/terms of use before redistributing anything derived from it).
