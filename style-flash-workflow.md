# Style-flash run cycle: workflow for any coding agent + GMI Cloud (Hy Image 3.5)

Makes a looping video where one run cycle plays with a different illustration style on every drawing.
Code supplies the poses, the image model draws each pose in its style, and code assembles the loop.

## Paste everything below into a coding agent

You are making a "style-flash run cycle" video: one gallop cycle of 12 drawings, each drawing in a different illustration style, cut so the style changes on every drawing.

**Inputs.** Ask me for anything missing; don't guess.
- Subject: default "a cat", side view, running to the right.
- 12 styles: the default list is below; I may replace any of them.
- GMI Cloud API key in the environment as `GMI_API_KEY`. Never print it, never write it into a file, never commit it.

**How it works.** An image model can't hold a pose from text alone, so code supplies it: draw the 12 poses as plain silhouettes, pass each silhouette to Hy Image 3.5 as a reference image, and ask for that exact silhouette redrawn in the style. Code then cleans the frames and assembles the loop.

**1. Draw the pose silhouettes (code).**
- 12 drawings, in this order: full stretch in the air, reach, descend, front paw lands, hind legs swing under, gathered, bunched, front lifts, hind push, drive, flight, stretch.
- Each one is a solid black silhouette of the subject on a pure white background, 1152x800 px, with the same ground line and the same centre in every frame. Save `poses/pose_00.png` to `poses/pose_11.png`.
- To save time, reuse the rig from https://github.com/shubhu121/cat-run-12-styles (`rig.py` holds the poses and a silhouette renderer). Otherwise draw your own.

**2. Make one test call and read the result.** The model is `hy-image-v3.5-preview` on GMI Cloud's Inference Engine, and jobs go through a queue:

```bash
# submit
curl -X POST "https://console.gmicloud.ai/api/v1/ie/requestqueue/apikey/requests" \
  -H "Authorization: Bearer $GMI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"hy-image-v3.5-preview","payload":{"prompt":"...","size":"1152x800","generate_max_pixels":921600}}'
# -> {"request_id":"...","status":"queued","outcome":null}

# poll every 3-5 s until status is success or failed
curl "https://console.gmicloud.ai/api/v1/ie/requestqueue/apikey/requests/<request_id>" \
  -H "Authorization: Bearer $GMI_API_KEY"
# -> {"status":"success","outcome":{"media_urls":[{"id":"0","url":"https://..."}]}}
```

Statuses are `queued`, `processing`, `success`, `failed`, `cancelled`. On success, download `outcome.media_urls[0].url`.

Check three things on the test call before generating anything else:
- The real output size. Sizes come back rounded to multiples of 16 (a 1920x1080 request returned 1920x1072). Resize to the size you need.
- How reference images are passed. The `image` field takes up to five reference URLs, but the exact shape is not documented: try `"image":["https://..."]`, then `"image":"https://..."`, then `"image":[{"url":"https://..."}]`. First try a `data:image/png;base64,...` value so nothing has to be uploaded; if the API rejects it, ask me where to host the pose images and use those URLs.
- The price per image shown in the console, so you can tell me the total before spending.

**3. Generate the 12 styled drawings.** For pose `i` with style `S`, send the pose silhouette as the reference and this prompt, with `{subject}` and `{style}` filled in:

> Redraw the reference image as a single {subject} in {style}. Keep the pose, silhouette, proportions and position exactly as in the reference. Side view, facing right. Flat solid cream background (#FAF3DC). No shadow, no ground, no text, no border, no extra objects.

- Generate 2 candidates per pose, 3 or 4 requests at a time, and save everything under `raw/`. Save every prompt you send to `prompts.json`.
- Default styles, one per drawing in this order: paper-cut dusk (layered cut paper, deep indigo with a lighter rim, charcoal paper hills in the corners); marker pop (bright yellow marker fill, wobbly orange outline, soft orange blotches); botanical ink (fresh green fill, dark green line-art leaf sprigs, dark green outline); x-ray (black silhouette with cream skeleton bones); pixel sprite (16-bit pixel art, orange tabby, dark outline, limited palette); bauhaus (periwinkle fill, navy geometric shapes, navy outline); soft pastel (airbrushed golden ochre, soft shading, no outline); point-lines (constellation of small indigo-to-coral dots joined by thin lines, no fill); stipple night (deep purple gradient, black stipple dots on the underside); neon (near-black body, glowing cyan outline, teal hatching); topo (magenta fill, white topographic contour lines); halftone (comic-book red, black halftone dots, bold black outline).

**4. Check each drawing and pick the best candidate.** For every candidate, threshold the non-background pixels into a mask and compare it with the pose silhouette (intersection over union). Report the score per drawing. Reject anything under about 0.6 and regenerate that pose with a stronger "identical silhouette" instruction. Look at the images yourself as well: no text, no extra objects, pose still readable.

**5. Clean up the frames (code).**
- Resize each picked image to 1080x750.
- Replace the background with one exact cream (#FAF3DC): flood-fill from the corners with a tolerance, and keep the subject untouched.
- Draw the same grey brush-stroke ground shadow under the subject in every frame, so it stays constant while the style changes.

**6. Assemble the video (code).**
- 24 fps. Hold each drawing for 2 frames (12 drawings per second, 1 s per cycle).
- 10 cycles, so 240 frames and a seamless 10 s loop.
- H.264, yuv420p, bt709, `-movflags +faststart`.
- Also write a 4x3 contact sheet of the 12 drawings.

**7. Verify before you hand over.**
- `ffprobe`: 1080x750, 24 fps, 240 frames, 10.0 s.
- Decode the MP4 and compare every frame with its source drawing (PSNR above 35 dB); the loop must close cleanly.
- Show me the contact sheet and the per-drawing pose scores.

**Rules.**
- Budget: 12 poses x 2 candidates is 24 images, about 0.60 USD at the listed 0.024 USD per image. Confirm the live price on the first call and tell me before going beyond 36 images.
- Do not upload my images to a third-party host without asking.
- If the reference edit keeps drifting no matter the prompt, fall back to a text-only prompt with a fixed pose description per drawing and say so; the style flash still works with looser pose matching.

## API facts behind this workflow (checked 2026-12-06)

- Model id `hy-image-v3.5-preview`; example request with `prompt`, `size`, `generate_max_pixels`; reference images in the `image` field (up to five URLs); 0.024 USD per image at 2K and below; about 20 s per image.
  Source: https://www.gmicloud.ai/en/blog/why-hy-image-35-preview-matters-what-held-up-when-i-tested-it
- Queue behaviour (submit, poll, status values, `outcome.media_urls`) is the same for the sibling image models, so it is documented here:
  https://docs.gmicloud.ai/model-quickstarts/image/gpt-image-2-generate and https://docs.gmicloud.ai/model-quickstarts/image/hunyuan-image-to-image
- Not confirmed: the per-model page for Hy Image 3.5 returned 404, so the exact shape of the `image` field, whether data URLs are accepted, and the allowed `size` values are untested. The workflow's step 2 exists to settle those on the first call.
