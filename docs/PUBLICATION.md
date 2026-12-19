# Publication checklist

This repository is currently private pending confirmation of redistribution rights.

## Data and privacy

- The original dataset and associated patient-level metadata are not included. Direct readers to the [original dataset record](https://doi.org/10.6084/m9.figshare.32056260) and [data descriptor](https://doi.org/10.1038/s41597-026-07567-8).
- The authors describe access for academic and non-commercial use. The dataset landing page's precise reuse terms should be verified directly before sharing any derived medical images, checkpoints or binaries.
- The paper's license is distinct from any license applicable to its dataset or to this code.
- Aggregate test metrics and confusion matrices contain no per-patient information. The source tree excludes raw images, split manifests, prediction rows, weights, APK and validation fixtures. Absolute machine paths in added JSON reports have been replaced with relative paths.
- Review source, commit history and dependency metadata for secrets and identifying details whenever new files are included. Never include private backup links, access keys or signing credentials.

## Code and third-party rights

- This project was developed using a course-provided classification workflow. Confirm the original course-material redistribution permission before making the source public.
- There is no verified project-wide license grant in this repository. Do not add an MIT or other broad license on behalf of unconfirmed rights holders.
- Retain the license headers of third-party files, including Gradle wrapper scripts. Verify the applicable wrapper distribution notices and the terms of Python, Android and pretrained-model dependencies before redistribution.
- The existing Android parity documentation describes historical tests; private fixtures and reports are not released here. Re-evaluate on intended devices as needed.

## Publication decision

Keep the repository private until the project owner confirms upstream course-code rights and reviews the remaining applicable terms. For a portfolio, accurately label the project as academic research and avoid clinical claims.
