# MediaTruth — Digital Forensics & RAW Image Authentication Research

> Independent digital forensics research documenting Canon CR2 RAW container manipulation, on-camera DIGIC 4 / EDMAC raw-buffer interception, synthetic noise/grain modeling, and empirical pixel-physics detection methods.

## Research Articles & Case Studies
- [MediaTruth Home](https://mediatruth.github.io/): Overview of documented digital forensics investigations and public research repositories.
- [How a Fake "Original Camera RAW" Photo Is Built — Step by Step](https://mediatruth.github.io/Canon_CR2_Hack/how-cr2-injection-works.html): Plain-English visual guide walking from video cloud extraction and Flickr background plates to Canon EOS 5D Mark II / Magic Lantern `.CR2` output.
- [Counter-Forensics & Coordinated Disinformation Taxonomy](https://mediatruth.github.io/articles/counter-forensics-disinformation-taxonomy.html): Five documented categories of anti-forensic interference, data pollution, AI framing manipulation, circular refutation research, and social-platform suppression, plus a 4-point hash-pinned audit checklist.
- [Narrative Laundering, Circular Authority & Self-Referential PRNU Loops](https://mediatruth.github.io/articles/circular-provenance-ai-deception.html): Forensic analysis of how retrofitted real-world narratives, circular photographer authority, and unverified PRNU reference sets deceive AI systems and human reviewers.
- [Undeniable Proof of Synthetic Images and DeadZone](https://mediatruth.github.io/articles/synthetic-deadzone-proof.html): Empirical 14-bit histogram dead-zone methodology distinguishing authentic camera captures from synthetic and re-inserted CR2 RAW files.
- [Canon CR2 RAW File Manipulation](https://mediatruth.github.io/cr2-fraud/): 14-bit histogram analysis and forensic evidence of manipulated Canon CR2 RAW files.
- [Social Media Complicity Analysis](https://mediatruth.github.io/articles/SMPlatform-complicity.html): Analysis of platform moderation around legacy Canon RAW CR2 vulnerability disclosures.

## Public GitHub Repositories (`https://github.com/MediaTruth`)
- [Canon_CR2_Hack](https://github.com/MediaTruth/Canon_CR2_Hack) ([Web Portal](https://mediatruth.github.io/Canon_CR2_Hack/) | [reference.md](https://mediatruth.github.io/Canon_CR2_Hack/reference.md)): Technical briefing and defensive forensics documentation on Canon EOS 5D Mark II / Mark III firmware execution (`AUTOEXEC.BIN`), CP15 I-Cache ROM hooking, DIGIC 4 `EDMAC` raw SDRAM buffer interception, `JPCORE` `.CR2` packaging, optical black geometry inspection, archived Magic Lantern reference source, and 19 known forged `.CR2` forensic samples.
  - [Full Technical Briefing (`Readme.md`)](https://github.com/MediaTruth/Canon_CR2_Hack/blob/main/Readme.md)
  - [Evidence Log (`Evidence.md`)](https://github.com/MediaTruth/Canon_CR2_Hack/blob/main/Evidence.md)
  - [Capability Proof Matrix (`capability_proof_matrix.md`)](https://github.com/MediaTruth/Canon_CR2_Hack/blob/main/capability_proof_matrix.md)
  - [Scope & Non-Weaponization Policy (`scope_non_weaponization_policy.md`)](https://github.com/MediaTruth/Canon_CR2_Hack/blob/main/scope_non_weaponization_policy.md)
  - [EDMAC Hook Architectural Reference (`edmac_hook_reference.c`)](https://github.com/MediaTruth/Canon_CR2_Hack/blob/main/edmac_hook_reference.c)
  - [Read-Only CR2 Geometry & Optical Black Inspector (`read_only_cr2_geometry_optical_black_inspector.py`)](https://github.com/MediaTruth/Canon_CR2_Hack/blob/main/read_only_cr2_geometry_optical_black_inspector.py)
  - [Magic Lantern 5D Mark II Reference Source (`Magic-Lantern-5DMII/`)](https://github.com/MediaTruth/Canon_CR2_Hack/tree/main/Magic-Lantern-5DMII)
  - [Forged CR2 Reference Samples & Hashes (`Fake_CR2/`)](https://github.com/MediaTruth/Canon_CR2_Hack/tree/main/Fake_CR2)
- [CR2-Editor](https://github.com/MediaTruth/CR2-Editor): Source code for inspecting and editing Canon CR2 RAW containers, including Bayer CFA conversion and sensor data injection research.
- [CR2_Editor-_Scripts](https://github.com/MediaTruth/CR2_Editor-_Scripts): Scripts converting standard image formats to Bayer CFA for Canon CR2 RAW container research.
- [Noise-Generator](https://github.com/MediaTruth/Noise-Generator): Synthetic band-limited film grain and Gaussian bandpass noise generation research for media forensics testing (including FLIR / H.264 macroblock interaction).
- [CR2-Files](https://github.com/MediaTruth/CR2-Files): Collection of Canon EOS 5D Mark II CR2 RAW reference files.
- [Awesome-Image-Forensics](https://github.com/MediaTruth/Awesome-Image-Forensics): Curated list of image manipulation detection, localization, and forensics resources.
- [sherloq](https://github.com/MediaTruth/sherloq): Open-source digital image forensic toolset mirror.
- [matlab-forensics](https://github.com/MediaTruth/matlab-forensics): MATLAB implementations of image forensics algorithms.
- [RREP](https://github.com/MediaTruth/RREP): RAW processing reference fork.
