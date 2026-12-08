# Orbit capture guide (OpenCamera3D Capture)

How to record an object orbit on a phone, such as a Pixel 10 Pro, so that it reconstructs faithfully in
3D. Each step below exists because structure-from-motion (SfM) needs **sharp, consistently exposed
frames** with **trackable texture** seen from **many directions**.

## 1. Set up the scene

- **Put a matte, non-repeating print under the object.** A spread of newspaper or a printed magazine page
  works well.
  - Its random text and pictures give the tracker hundreds of distinct, stable features right next to
    the object. Those features are visible in every frame, even where the object itself is plain or
    shiny.
  - The print also defines a flat **table plane**, which fixes scale, "up" and the ground for the
    reconstruction.
- **Avoid glossy paper, screens and repeating patterns** such as checkerboards, grid cutting mats, tiles
  or tablecloth weaves.
  - Gloss moves its highlights as you walk, which creates fake features.
  - Repeating patterns look identical in many places, so matches jump between copies and the camera
    path breaks.
- **Use bright, diffuse light.** Light from a window on an overcast day, or a few lamps bounced off walls
  or ceiling, works well. Avoid a single hard spotlight.
  - The app caps the shutter at 1/250 s to stop motion blur, so dim scenes become dark or noisy. If the
    app shows "Scene too dark for the short shutter", add light.
  - Under mains-powered LED or fluorescent lights at short shutters, faint flicker bands can appear.
    Daylight or flicker-free lamps avoid them.
- **The object must not move.** Don't touch it, and keep pets, people and fans away. Only the phone
  moves.

## 2. Configure the app (once)

1. Open **Settings → IMU settings…** and turn on **"Enable sync video IMU recording"**. The capture ZIP
   is synchronized only with this on.
2. In the same screen, under **3D orbit capture**:
   - leave **"Lock exposure, focus, white balance and 1x lens"** on;
   - keep **Maximum exposure time** at **1/250 s** (choose 1/500 s for faster walking in bright light);
   - leave **"Show predicted motion blur"** on.
3. Switch to **video** mode and use the **1x** lens. Zoom is reset to 1.0 while recording. 1920×1080 at 30
   fps is the safe default. 3840×2160 at 30 fps also works and gives more detail per frame. Leave video
   stabilization off; the app disables it during capture anyway.

## 3. Record

1. **Frame the whole object** with a margin of mat around it. Keep it whole in the frame for the entire
   recording; don't crop it at the edges.
2. Point at the object and wait about 1 second, so exposure, focus and colour settle. Then press record.
   The app locks them at that moment, so **meter on the scene you will record**.
3. **Walk 2–3 slow rings around the object at different heights:**
   - **low**: about 10–20° above the table, almost side-on;
   - **middle**: about 30–45°;
   - **high**: about 60–70°, looking down. Don't record only high angles: the sides and the underside
     edges won't reconstruct.

   Do one full ring per height, overlapping the start of each ring by a quarter turn.
4. **Move slowly and smoothly.** At 1/250 s and 1920×1080, the blur limit is about **10°/s**, so a full
   ring takes **at least 40 seconds**; plan on 45–60 s. At 3840×2160 every degree spans twice as many
   pixels, so a ring takes at least 80 s, or choose 1/500 s in bright light to keep it near 40 s.
   - Watch the **blur indicator** at the top of the screen. It should stay on "Blur x.x px". If it
     turns red with "slow down", slow down until it clears; it holds brief jerks for a moment.
   - Hand shake, rolling and twisting the phone count too. Hold the phone with both hands near your
     chest and turn your whole body, or walk sideways in small steps.
   - The indicator assumes pure rotation, so it is pessimistic for the object at the orbit centre and
     exact for the background. An occasional short red flash is acceptable; a red ring is not.
5. Keep the distance roughly constant. Don't walk closer partway through a ring; focus is locked.
6. Stop recording. The app writes a ZIP under `Android/data/org.opencamera3d.capture/files/capture_packages/`.
   Check that the on-screen result is **synchronized**, not "video only".

## 4. No mat? Use a textured, static environment

If you can't put paper under the object:

- Place the object on a **textured, matte surface** such as wood grain, a patterned rug or rough stone.
  Avoid plain white, glass or glossy surfaces.
- Make sure **static texture is in view behind it**: books, shelves or posters. Avoid blank walls,
  windows and anything moving, such as screens or people.
- Expect a weaker table plane and scale. Fill more of the frame with the object, and record all three
  rings.

## 5. Why these rules (short version)

| Rule | Reason |
| --- | --- |
| Short shutter, slow orbit | Motion blur ≈ angular speed × exposure × focal length in px. At 1/250 s and fx ≈ 1340 px (1080p), 19 °/s gives about 1.8 px of blur, which wipes out the fine features SfM matches. |
| Locked exposure, white balance and focus | Matching assumes the same point looks the same in every frame. Auto exposure and white balance drift breaks that, and refocusing changes the intrinsics. |
| 1x lens, no zoom, no stabilization | One fixed camera model. The app records the exact intrinsics and lens distortion, so the reconstruction can use them instead of guessing. |
| Mat + diffuse light | Dense, stable, unique features near the object, plus a ground plane. |
| Several heights | Triangulation needs views from different directions. One ring leaves the object's top or sides poorly constrained. |

Technical details of what is recorded are in [CAPTURE_PACKAGE_SPEC.md](CAPTURE_PACKAGE_SPEC.md).
