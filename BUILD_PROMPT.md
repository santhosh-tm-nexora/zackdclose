# ZackDClose build prompt

Build a new Windows-first Python project from scratch in `D:\zackdclose`. The goal is a local CLI that makes short vertical 3D CGI explainers using Gemini Omni 1.2 Flash. Write the project code, narration scripts, shot plans, and generation prompts from scratch. Use this directory for the work and leave the existing Animod project untouched.

## Two modes

- **Original mode** takes a topic or a user-written script. From a topic, write an original narration script with a hook, a clear visual demonstration, and a payoff. From a supplied script, preserve the text unless the user requests edits. Plan the visuals against the narration timing. Write a shared visual brief for the recurring subjects, props, environment, lighting, and camera, then write a specific generation prompt for each sequence.
- **Reference mode** takes a local reference MP4 the user owns or has permission to recreate. Use FFprobe and FFmpeg to inspect it, identify cuts, and extract representative frames. Record each shot's timing, framing, camera motion, subject action, lighting, and transition. Write fresh prompts to generate new footage that matches the reference as closely as the model allows. Use the provided video or extracted frames as conditioning only when supported and approved for upload. Assemble the final video from new footage. Provide a side-by-side preview and report the main differences in timing, framing, action, and continuity.

## Model and continuity

Use Google's `gemini-omni-1.2-flash` as the primary video model for both modes. Verify the official API endpoint, authentication method, available controls, and pricing for the selected Google surface before implementing the adapter. Keep provider-specific code in one module and make the model ID configurable.

For a short continuous action, try generating it as one sequence. For a longer short, plan cuts around complete actions and use shared visual references and supported video extension or boundary-frame controls where they fit. Track the subject, prop positions, direction of movement, pose, and scene state at both sides of each join. Review the first and last frames and sample both sides of each cut. Preserve deliberate hard cuts in reference mode. Expose a way to regenerate one sequence and keep the rest of the run. Validate each request against that operation's duration and input limits.

## First working version

1. Build `original` and `reference` CLI commands with a local `--plan-only` mode. Save editable narration, the shot plan, exact prompts, reference frames where relevant, and a request manifest in the run directory. For offline original planning, accept a supplied script and ship a complete authored example.
2. Implement the Omni adapter and keep generation behind an explicit `--generate` flag. Show the proposed requests and estimated cost first. Keep credentials out of source control and logs. Save provider IDs when available, exact request settings, clip paths, and errors. Reuse completed clips when resuming.
3. Use FFmpeg to assemble and verify a portrait MP4. Default the final export to 1080 × 1920 at 30 fps. Keep audio editable and separate during assembly. Support a supplied narration track and time captions to the narration. Strip unwanted generated speech when replacing the generated audio.
4. Add a README with setup and exact commands. Run one local example in each mode and verify assembly offline using generated test fixtures. When a paid generation run is authorized, try a single short sequence in each mode before submitting a full Short.

Start by creating the runnable project and doing the offline checks. Deliver the files, commands, and actual verification results. Report any missing live model access or reference input needed for the paid pilot.

Google model documentation  
https://docs.cloud.google.com/gemini/platform/models/gemini/omni-1-2-flash
