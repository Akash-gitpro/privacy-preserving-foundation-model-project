# Privacy design

Hospitals and old-age homes cannot stream raw video of patients. The system is
built so that **raw pixels never leave the vision pipeline**.

| Mode | What is kept | Use |
|---|---|---|
| `none` | everything | development only |
| `blur_face` | room + body, faces pixelated (mosaic, not Gaussian blur) | common wards, where staff need to see the scene |
| `blur_person` | room, every body pixelated | shared rooms |
| `skeleton` | only the 17-point pose skeleton on black | bedrooms, bathrooms; strongest privacy |

* `VisionPipeline.process()` runs pose on the raw frame, immediately creates
  the privacy frame, and from then on only uses the privacy frame (display,
  saved video, per-person crops for the fall model, alert images).
* **Fail-safe**: in blur modes, if nobody is detected the whole frame is
  pixelated, so a missed detection cannot leak a face.
* **Known limit**: when *some* people are detected but another is missed (heavy
  occlusion, cut at the frame edge), the missed person is not blurred. Use
  `skeleton` where this matters.
* **Train on what you deploy**: `scripts/prepare_dataset.py <ds> --cache --privacy skeleton`
  builds privacy-filtered training caches, and `data.privacy=skeleton` trains/tests
  on them, so "accuracy with privacy vs without" is a direct, honest comparison.
* Zone files and any recordings are site-specific and git-ignored.
* **Alert snapshots** (step 7): the picture sent with an alert is the same
  privacy-filtered frame shown on screen (blurred faces or skeleton only), saved to
  `runs/snapshots/` (git-ignored). Contacts outside the hospital (`image: false`)
  get text only. Bot tokens, passwords and the contact list live in `.env` and
  `configs/contacts.yaml`, both git-ignored.
