"""The "Central points" tab, taken out of the dashboard (ui/app.py) on 2026-12-03: not needed for now.

To bring it back: add "🎯 Central points" to st.tabs(...) in ui/app.py as `points_tab`, and paste the
block below back in before the "tab 5: video builder" section. It uses helpers defined in ui/app.py
(hms, embedder, qa_index, sentences_df, captions_for, download_from_drive, cloud_download_size, CP).
The logic itself stays in src/scripts/central_points.py, point_video.py and generate_all_points.py.
"""
# flake8: noqa
# =============================================================== tab 4: central points
with points_tab:
    import central_points as CP

    st.write("Group every interview answer by its **central point** (answer-driven), find the sentence that makes "
             "the point, and list a clip for each: up to 10 s of the question, then 10–15 s of the answer around "
             "that sentence. Review it, then download the **master CSV** (with Google Drive paths).")
    if not QA_SENTENCES.exists():
        st.warning("No transcript data yet: build it first: ./build-search-index.sh (see SCRIPTS.md).")
    else:
        st.session_state.setdefault(
            "cp_points", pd.DataFrame({"Central point": list(CP.DEFAULT_POINTS),
                                       "What it sounds like": list(CP.DEFAULT_POINTS.values())}))
        with st.expander(f"Central points ({len(st.session_state['cp_points'])}) — click to edit, add or remove"):
            st.caption("Write the description the way a speaker would say it: that matches best. "
                       "Add rows at the bottom; select a row and press Delete to remove it.")
            edited_points = st.data_editor(
                st.session_state["cp_points"], num_rows="dynamic", hide_index=True, width="stretch",
                key="cp_points_editor",
                column_config={"What it sounds like": st.column_config.TextColumn(width="large")},
            )
            if st.button("↩️ Reset to the default points", key="cp_reset"):
                st.session_state.pop("cp_points", None)
                st.session_state.pop("cp_points_editor", None)
                st.rerun()

        o1, o2, o3, o4 = st.columns([1, 1, 1, 1.2])
        cp_min = o1.slider("How clearly it must make the point", 0.60, 0.90, 0.70, 0.01, key="cp_min",
                           help="Higher = fewer, clearer answers. 0.70 keeps most real answers; below that it gets noisy")
        cp_q = o2.number_input("Question clip (s)", 0.0, 30.0, 10.0, step=1.0, key="cp_q")
        cp_a = o3.slider("Answer clip (s)", 3, 60, (10, 15), key="cp_a",
                         help="Around the central sentence, on sentence boundaries")
        cp_skip = o4.checkbox("Skip internal meetings and English lessons", value=True, key="cp_skip",
                              help="Board meeting and the English-lesson recordings aren't interviews")

        if st.button("🎯 Find central points", type="primary", key="cp_go"):
            pts = {str(r["Central point"]).strip(): str(r["What it sounds like"]).strip()
                   for _, r in edited_points.iterrows()
                   if str(r.get("Central point") or "").strip() and str(r.get("What it sounds like") or "").strip()}
            if not pts:
                st.error("Add at least one central point (name and description).")
            else:
                st.session_state["cp_points"] = edited_points

                def rel_video(source_file: str) -> str:
                    from montage import find_video_for_srt

                    if CONTENT_ROOT is None:
                        return ""
                    v = find_video_for_srt(CONTENT_ROOT / source_file)
                    return str(v.relative_to(CONTENT_ROOT)) if v else ""

                with st.status("Finding central points…", expanded=True) as status:
                    pairs, _ = qa_index(QA_SENTENCES.stat().st_mtime)
                    bar = st.progress(0.0, text="Reading answers (first time ~2 min, then saved)…")
                    df = CP.find_central_points(
                        pairs, embedder()._embed, pts, min_score=cp_min,
                        exclude_roles=CP.DEFAULT_EXCLUDE_ROLES if cp_skip else (),
                        question_s=cp_q, answer_min_s=cp_a[0], answer_max_s=cp_a[1], video_path=rel_video,
                        on_progress=lambda d, t: bar.progress(d / t, text=f"Reading answers: {d}/{t} sentences"),
                    )
                    bar.progress(1.0, text="Done")
                    status.update(label=f"{len(df)} answers matched to {df['central_point'].nunique() if len(df) else 0} "
                                        "central points", state="complete")
                st.session_state["cp_results"] = df
                for k in [k for k in st.session_state if str(k).startswith("cp_table")]:
                    del st.session_state[k]

        df = st.session_state.get("cp_results")
        if df is not None:
            if df.empty:
                st.info("No answers matched. Lower “How clearly it must make the point”.")
            else:
                st.subheader("Summary")
                summ = CP.summary(df)
                summ["answer_seconds"] = summ["answer_seconds"].map(lambda s: hms(s))
                st.dataframe(summ.rename(columns={"central_point": "Central point", "answers": "Answers",
                                                  "people": "People", "answer_seconds": "Answer time"}),
                             hide_index=True, width="stretch")

                st.subheader("Master CSV")
                show = st.multiselect("Show central points", list(dict.fromkeys(df["central_point"])),
                                      key="cp_show", placeholder="All")
                st.caption("Review here: untick **include** to drop a clip, edit **highlight** (the on-screen "
                           "“Name: point” line). Your edits go into the CSV download.")
                view = df if not show else df[df["central_point"].isin(show)]
                cols = ["central_point", "rank_in_point", "include", "score", "highlight", "speaker", "role",
                        "question", "question_start", "answer_clip_start", "answer_clip_end", "answer_clip_s",
                        "video_drive_path", "central_sentence", "also_about", "full_answer"]
                table = view.assign(include=view["include"].eq("yes"))[cols]
                edited = st.data_editor(
                    table, hide_index=True, width="stretch", key="cp_table_" + "|".join(show),
                    disabled=[c for c in cols if c not in ("include", "highlight")],
                    column_config={
                        "include": st.column_config.CheckboxColumn("include", width="small"),
                        "score": st.column_config.NumberColumn(format="%.2f", width="small"),
                        "highlight": st.column_config.TextColumn(width="medium"),
                        "full_answer": st.column_config.TextColumn(width="large"),
                    },
                )
                # put the edits back into the full result, so the download has every row
                full = df.copy()
                full.loc[edited.index, "include"] = edited["include"].map({True: "yes", False: "no"})
                full.loc[edited.index, "highlight"] = edited["highlight"]
                st.session_state["cp_results"] = full
                kept = int(full["include"].eq("yes").sum())
                st.download_button(f"⬇️ Download master CSV ({kept} included of {len(full)})",
                                   full.to_csv(index=False).encode("utf-8"), "central_points_master.csv",
                                   "text/csv", type="primary")
                if CONTENT_ERROR:
                    st.caption("Video paths are empty until the Drive folder is set in config.toml.")

                # ---- one folder per central point in the output folder
                st.subheader("Generate per central point")
                try:
                    from project_config import output_dir

                    out_root, out_error = output_dir(), None
                except ConfigError as exc:
                    out_root, out_error = None, str(exc)
                if out_error:
                    st.error(f"Can't save: {out_error}")
                else:
                    shown = str(out_root).split("Shared drives/", 1)[-1] if "Shared drives/" in str(out_root) \
                        else str(out_root)
                    st.caption(f"Saved to **{shown}/<central point>/** "
                               f"({'your Drive folder, mounted by Docker' if os.environ.get('OUTPUT_DIR') else 'output_dir in config.toml'}). "
                               "Only included rows are saved, best match first.")
                    v1, v2, v3 = st.columns([1, 1.2, 1.6])
                    cp_size = v1.selectbox("Video size", ["1280×720", "1920×1080"], key="cp_size")
                    cp_burn = v2.checkbox("Burn transcript into the video", value=True, key="cp_burn",
                                          help="Off: the transcript comes as a separate .srt (add it on YouTube / "
                                               "in an editor). On: also drawn on the video")
                    cp_question = v3.radio("Interviewer's question", ["once", "none", "each"], horizontal=True,
                                           key="cp_question",
                                           format_func={"once": "Once, at the start", "none": "None",
                                                        "each": "Before every answer"}.get)
                    for i, point in enumerate(dict.fromkeys(full["central_point"])):
                        rows = full[full["central_point"] == point]
                        n_in = int(rows["include"].eq("yes").sum())
                        secs = rows.loc[rows["include"].eq("yes"), "answer_clip_s"].sum()
                        with st.container(border=True):
                            c_name, c_csv, c_vid = st.columns([3, 1, 1])
                            need = cloud_download_size(rows.loc[rows["include"].eq("yes"), "video_drive_path"])
                            c_name.markdown(f"**{point}**  \n{n_in} clips · {rows['speaker'].nunique()} people · "
                                            f"{hms(secs)} of answers · "
                                            + (f"⬇️ needs {need} from Drive" if need else "✅ videos on this computer")
                                            + f"  \n`{CP.folder_name(point)}/`")
                            if c_csv.button("📄 Generate CSV", key=f"cp_csv_{i}", disabled=n_in == 0):
                                try:
                                    path = CP.save_point_csv(full, point, out_root)
                                    c_name.success(f"Saved {n_in} clips → `{CP.folder_name(point)}/{path.name}`")
                                except Exception as exc:  # noqa: BLE001
                                    c_name.error(f"Couldn't save: {exc}")
                            if c_vid.button("🎬 Generate video", key=f"cp_vid_{i}", disabled=n_in == 0 or CONTENT_ROOT is None,
                                            help="One video for this point (the answers, best first), each clip "
                                                 "also as its own file in clips/, plus transcript SRT, "
                                                 "“Name: point” SRT, MP3 and clips.csv"):
                                st.session_state["cp_make_video"] = point
                    point = st.session_state.pop("cp_make_video", None)
                    if point:
                        import point_video as PV

                        rows = PV.point_rows(full, point)
                        videos = [PV.video_on_disk(p, CONTENT_ROOT) for p in rows["video_drive_path"]]
                        missing = rows.loc[[v is None or not v.exists() for v in videos], "speaker"].tolist()
                        if missing:
                            st.warning(f"Skipping {len(missing)} clip(s) with no video next to the transcript: "
                                       + ", ".join(missing))
                        try:
                            with st.status(f"Making the video for “{point}”…", expanded=True) as status:
                                download_from_drive([v for v in videos if v is not None and v.exists()], status)
                                status.update(label=f"Cutting and joining clips for “{point}”…")
                                bar = st.progress(0.0)
                                sents = sentences_df()
                                result = PV.build_point_video(
                                    rows, point, out_root, CONTENT_ROOT,
                                    lambda src, s, e: captions_for(sents, src, s, e) if sents is not None else [],
                                    size=(1920, 1080) if cp_size.startswith("1920") else (1280, 720),
                                    burn_captions=cp_burn, snap_to_pauses=True, question=cp_question,
                                    on_progress=lambda d, n, name: bar.progress(d / n, text=f"{d}/{n}  {name}"),
                                )
                                status.update(label=f"Video ready: {point}", state="complete")
                            st.success(f"Saved to `{CP.folder_name(point)}/`: "
                                       + ", ".join(f"`{p.name}`" for p in result.values())
                                       + f" ({len(list(result['clips'].glob('*.mp4')))} clip files in `clips/`)")
                            st.video(str(result["video"]))
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Couldn't make the video for “{point}”: {exc}")


