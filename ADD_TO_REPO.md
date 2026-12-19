# Add this portfolio bundle to your repository

This is the documentation and asset overlay for your existing Phase 130.2 project. It does not replace your application or earlier research modules.

1. Extract into your original project root (the folder containing reframing_web_app). Back up and merge local versions of files if they already exist.
2. Review LICENSE and THIRD_PARTY_NOTICES.md before accepting AGPL-3.0 for your original contributions.
3. Merge .gitignore.portfolio into your existing root .gitignore. In particular, include the exact four demo MP4 exceptions. If docs/ or docs/demo/ itself is ignored, unignore those directories as appropriate.
4. Verify that the public repository includes the complete corresponding application source/configuration/scripts you intend to publish, excluding private videos, personal tracking data, weights, caches and credentials. Check already-tracked files and history separately.
5. Review staged files and push.

```powershell
git status
git add README.md LICENSE THIRD_PARTY_NOTICES.md docs scripts/generate_portfolio_demo.py
git add .gitignore
git diff --cached --name-only
git commit -m "Document architecture, benchmarks, original demo and license"
git push
```

If Git is not initialized, first initialize the root repository and add its actual remote. Stage the app source in a separate or combined commit. These commands are examples to run on your machine after reviewing the intended public content; nothing has been pushed by this bundle.
