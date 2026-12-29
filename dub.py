import os, sys, re, csv, wave, queue, threading, subprocess, tempfile, traceback
if sys.stdout is None: sys.stdout = open(os.devnull, "w")
if sys.stderr is None: sys.stderr = open(os.devnull, "w")
import numpy as np, imageio_ffmpeg

SR, MAX_SPEED = 48000, 1.3
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BASE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")

def ffmpeg(*args):
    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", *args], capture_output=True, creationflags=NOWIN)
    if p.returncode: raise RuntimeError(p.stderr.decode("utf-8", "ignore")[-500:])
    return p.stdout

def decode(path, speed=1.0):
    raw = ffmpeg("-i", path, "-af", f"atempo={speed:.3f}", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-")
    x = np.frombuffer(raw, np.float32)
    loud = np.flatnonzero(np.abs(x) > 0.01)
    return x[loud[0]:loud[-1]+1] if len(loud) else x[:0]

def speak(tts, text, voice, path):
    tts.save(tts.infer(text, voice=voice), path)

def read_srt(path, lab):
    cues = []
    for block in re.split(r"\n\s*\n", open(path, encoding="utf-8-sig").read().replace("\r", "")):
        m = TIME.search(block)
        if not m: continue
        g = [int(x) for x in m.groups()]
        body = re.sub(r"<[^>]+>", "", block[m.end():]).strip()
        tag = re.match(r"([AB]):\s*", body)
        if tag:
            if tag[1] != lab: raise ValueError(f"Chọn nhầm ô: {os.path.basename(path)} có câu nhãn {tag[1]}.")
            body = body[tag.end():]
        sec = lambda a: a[0]*3600 + a[1]*60 + a[2] + a[3]/1000
        cues.append((sec(g[:4]), sec(g[4:]), lab, " ".join(body.split())))
    return cues

def write_wav(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1)*32767).astype(np.int16).tobytes())

def place(cues, clips, cache):
    # xep tung cau len timeline: khong de len nhau, doc nhanh toi da MAX_SPEED
    out, free = [], 0.0
    for i, (start, end, lab, text) in enumerate(cues):
        nxt = cues[i+1][0] if i+1 < len(cues) else end + 3
        raw = clips.get((lab, text))
        if not raw:
            out.append((start, end - start, None, 0)); continue
        if (raw, 1.0) not in cache: cache[raw, 1.0] = decode(raw)
        at = max(start, free)
        speed = round(min(MAX_SPEED, max(1.0, len(cache[raw, 1.0])/SR/max(0.3, nxt-at-0.05))), 2)
        if (raw, speed) not in cache: cache[raw, speed] = decode(raw, speed)
        x = cache[raw, speed]
        free = at + len(x)/SR
        out.append((at, len(x)/SR, x, max(0, free - nxt)))
    return out

def mix(items):
    track = np.zeros(max([int((a+d)*SR)+1 for a, d, x, _ in items if x is not None], default=1), np.float32)
    for a, d, x, _ in items:
        if x is not None: track[int(a*SR):int(a*SR)+len(x)] += x
    return track

def stamp(t):
    ms = round(t*1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"

def line_name(n, lab, at):
    return f"{n:04}_{'nam' if lab == 'A' else 'nu'}_{stamp(at).replace(':', '-').replace(',', '.')}.wav"

def main():
    import time, shutil, cv2, tkinter as tk
    from tkinter import filedialog
    from PIL import Image, ImageTk
    import customtkinter as ctk, ui, winsound
    from vieneu import Vieneu
    ctk.set_appearance_mode("dark")
    root = ctk.CTk(fg_color=ui.BG); ui.init_fonts(root)
    root.title("Lồng tiếng"); root.geometry("1100x760")
    root.columnconfigure(0, weight=1); root.rowconfigure(1, weight=1)
    q, tmp, clips, cache = queue.Queue(), tempfile.mkdtemp(), {}, {}
    S = {"cues": [], "items": [], "sel": 0, "job": None, "cap": None, "tts": None, "busy": False}
    paths = {k: tk.StringVar() for k in ("A", "B", "V")}
    menus, PPS = {}, 60

    top = ui.card(root); top.grid(row=0, column=0, sticky="ew", padx=12, pady=8); top.columnconfigure(1, weight=1)
    def choose(k):
        p = filedialog.askopenfilename()
        if not p: return
        stop(); paths[k].set(p)
        if k == "V": S["cap"] = cv2.VideoCapture(p); return
        try: reload()
        except Exception as e: paths[k].set(""); say(f"LỖI: {e}")
    for r, (k, name) in enumerate((("A", "Sub NAM"), ("B", "Sub NỮ"), ("V", "Video (không bắt buộc)"))):
        ctk.CTkLabel(top, text=name, font=ui.font()).grid(row=r, column=0, padx=10, pady=3, sticky="w")
        ctk.CTkEntry(top, textvariable=paths[k], font=ui.font()).grid(row=r, column=1, sticky="ew")
        ui.button(top, "Chọn…", lambda k=k: choose(k), width=70).grid(row=r, column=2, padx=8)
        if k != "V":
            menus[k] = ctk.CTkOptionMenu(top, values=["Đang tải giọng…"], width=200, font=ui.font())
            menus[k].grid(row=r, column=3, padx=8)

    screen = tk.Label(root, bg="black", fg="gray", text="Xem trước video")
    screen.grid(row=1, column=0, sticky="nsew", padx=12)
    canvas = tk.Canvas(root, height=130, bg="#1C1C1E", highlightthickness=0)
    canvas.grid(row=2, column=0, sticky="ew", padx=12, pady=(8, 0))
    scroll = ctk.CTkScrollbar(root, orientation="horizontal", command=canvas.xview)
    scroll.grid(row=3, column=0, sticky="ew", padx=12); canvas.config(xscrollcommand=scroll.set)
    canvas.bind("<MouseWheel>", lambda e: canvas.xview_scroll(-e.delta//40, "units"))

    edit = ctk.CTkEntry(root, font=ui.font(17), height=40)
    edit.grid(row=4, column=0, sticky="ew", padx=12, pady=8)
    bar = ctk.CTkFrame(root, fg_color="transparent"); bar.grid(row=5, column=0, sticky="w", padx=12)
    info = ctk.CTkLabel(root, text="Đang nạp giọng…", font=ui.font()); info.grid(row=7, column=0, sticky="w", padx=14, pady=4)
    def say(m): info.configure(text=m)

    def draw():
        S["items"] = place(S["cues"], clips, cache)
        canvas.delete("all")
        for i, ((at, dur, x, late), c) in enumerate(zip(S["items"], S["cues"])):
            x0, y = at*PPS, 12 if c[2] == "A" else 70
            color = "#555" if x is None else "#007AFF" if c[2] == "A" else "#FF2D55"
            line = "#FFD60A" if i == S["sel"] else "#FF9F0A" if late > 0.1 else ""
            tag = f"c{i}"
            canvas.create_rectangle(x0, y, x0+max(dur*PPS, 4), y+48, fill=color, outline=line, width=3, tags=tag)
            canvas.create_text(x0+4, y+24, anchor="w", fill="white", text=c[3][:max(1, int(dur*PPS/9))], tags=tag)
            canvas.tag_bind(tag, "<Button-1>", lambda e, i=i: select(i))
        end = max([(a+d)*PPS for a, d, *_ in S["items"]], default=0)
        canvas.config(scrollregion=(0, 0, end+400, 130))
        S["width"] = end + 400

    def select(i):
        if not S["cues"]: return
        stop(); S["sel"] = i = max(0, min(i, len(S["cues"])-1))
        edit.delete(0, "end"); edit.insert(0, S["cues"][i][3])
        draw()
        canvas.xview_moveto(max(0, S["items"][i][0]*PPS - 300)/S["width"])
        late = S["items"][i][3]
        say(f"Câu {i+1}/{len(S['cues'])}" + (f" · tràn {late:.1f}s, nên rút gọn" if late > 0.1 else ""))

    def reload():
        S["cues"] = sorted([list(c) for k in "AB" if paths[k].get() for c in read_srt(paths[k].get(), k)])
        select(0)

    def save():
        c = S["cues"][S["sel"]]
        new = " ".join(edit.get().split())
        if not new or new == c[3]: return
        c[3], path = new, paths[c[2]].get()
        if not os.path.isfile(path + ".bak"): shutil.copy(path, path + ".bak")
        rows = [x for x in S["cues"] if x[2] == c[2]]
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write("".join(f"{n}\n{stamp(x[0])} --> {stamp(x[1])}\n{x[3]}\n\n" for n, x in enumerate(rows, 1)))

    def generate(only=None):
        if S["busy"] or not S["tts"] or not S["cues"]: return say("Hãy đợi nạp giọng và chọn file sub.")
        voices = {k: S["voices"][m.get()] for k, m in menus.items()}
        todo = [S["cues"][S["sel"]]] if only else list(S["cues"])
        S["busy"] = True; stop()
        def work():
            try:
                for n, (_, _, lab, text) in enumerate(todo):
                    if not re.search(r"\w", text): continue
                    raw = os.path.join(tmp, f"{len(cache)}_{n}_{time.time_ns()}.wav")
                    speak(S["tts"], text, voices[lab], raw)
                    clips[lab, text] = raw
                    q.put(("say", f"Đang tạo giọng {n+1}/{len(todo)}"))
                q.put(("done", only))
            except Exception as e: q.put(("say", f"LỖI: {e}"))
            S["busy"] = False
        threading.Thread(target=work, daemon=True).start()

    def reread():
        if S["cues"] and not S["busy"]: save(); generate(only=True)
    edit.bind("<Return>", lambda e: reread())

    def stop():
        if S["job"]: root.after_cancel(S["job"]); S["job"] = None
        winsound.PlaySound(None, 0)

    def play(original=False):
        stop()
        if not S["cues"]: return
        c, item = S["cues"][S["sel"]], S["items"][S["sel"]]
        wav = os.path.join(tmp, "play.wav")
        if original:
            if not paths["V"].get(): return say("Chưa chọn video.")
            t, dur = c[0], c[1]-c[0]+0.3
            ffmpeg("-ss", str(t), "-t", str(dur), "-i", paths["V"].get(), "-vn", wav)
        else:
            if item[2] is None: return say("Câu này chưa tạo giọng.")
            t = item[0]; part = mix(S["items"])[int(t*SR):]; dur = len(part)/SR
            write_wav(wav, part)
        if S["cap"]: S["cap"].set(cv2.CAP_PROP_POS_MSEC, t*1000)
        winsound.PlaySound(wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
        t0 = time.perf_counter()
        head = canvas.create_line(t*PPS, 0, t*PPS, 130, fill="white", width=2)
        def tick():
            now = time.perf_counter() - t0
            if now >= dur: S["job"] = None; return
            x = (t+now)*PPS
            canvas.coords(head, x, 0, x, 130)
            canvas.xview_moveto(max(0, x-300)/S["width"])
            cap = S["cap"]
            if cap and cap.grab():
                while cap.get(cv2.CAP_PROP_POS_MSEC) < (t+now)*1000 and cap.grab(): pass
                ok, frame = cap.retrieve()
                if ok:
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    img.thumbnail((max(320, screen.winfo_width()-4), max(180, screen.winfo_height()-4)))
                    screen.photo = ImageTk.PhotoImage(img); screen.config(image=screen.photo)
            S["job"] = root.after(30, tick)
        tick()

    def export():
        if S["busy"] or not S["cues"]: return
        missing = sum(x is None and bool(re.search(r"\w", c[3])) for (_, _, x, _), c in zip(S["items"], S["cues"]))
        if missing: return say(f"Còn {missing} câu chưa tạo giọng.")
        first = paths["A"].get() or paths["B"].get()
        out = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")],
                                           initialfile=re.sub(r"_(nam|nu)\.srt$|\.srt$", "", os.path.basename(first)) + "_longtieng.wav")
        if out: write_wav(out, mix(S["items"])); say(f"Đã xuất: {out}")

    def save_one():
        if S["busy"] or not S["cues"]: return
        i = S["sel"]; at, _, x, _ = S["items"][i]
        if x is None: return say("Câu này chưa tạo giọng.")
        out = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")],
                                           initialfile=line_name(i+1, S["cues"][i][2], at))
        if out: write_wav(out, x); say(f"Đã lưu: {out}")

    def save_each():
        if S["busy"]: return
        ready = [(n, c[2], it[0], it[2]) for n, (c, it) in enumerate(zip(S["cues"], S["items"]), 1) if it[2] is not None]
        if not ready: return say("Chưa có câu nào được tạo giọng.")
        folder = filedialog.askdirectory()
        if not folder: return
        out = os.path.join(folder, "tung_cau_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out, exist_ok=True)
        for n, lab, at, x in ready: write_wav(os.path.join(out, line_name(n, lab, at)), x)
        say(f"Đã lưu {len(ready)} file vào {out}")

    bar2 = ctk.CTkFrame(root, fg_color="transparent"); bar2.grid(row=6, column=0, sticky="w", padx=12, pady=(6, 0))
    for text, cmd, main_ in (("Xuất 1 file chung", export, True), ("Tải câu này", save_one, False), ("Tải rời tất cả câu", save_each, False)):
        ui.button(bar2, text, cmd, primary=main_, width=150).pack(side="left", padx=3)

    for text, cmd, main_ in (("Tạo giọng", generate, True), ("◀", lambda: select(S["sel"]-1), False), ("▶", lambda: select(S["sel"]+1), False),
            ("Lưu và đọc lại câu", reread, False), ("Phát giọng từ đây", play, False), ("Nghe tiếng gốc", lambda: play(True), False),
            ("Dừng", stop, False)):
        ui.button(bar, text, cmd, primary=main_, width=44 if len(text) == 1 else 110).pack(side="left", padx=3)

    def load():
        try:
            S["tts"] = Vieneu(); S["voices"] = dict(S["tts"].list_preset_voices())
            q.put(("voices", list(S["voices"])))
        except Exception as e: q.put(("say", f"LỖI: {e}"))

    def poll():
        while not q.empty():
            kind, v = q.get()
            if kind == "say": say(v)
            elif kind == "voices":
                for i, m in enumerate(menus.values()): m.configure(values=v); m.set(v[min(i, len(v)-1)])
                say("Đã nạp giọng.")
            else:
                select(S["sel"])
                if v: play()
                else: say(f"Xong. {sum(x[3] > 0.1 for x in S['items'])} câu tràn (viền cam).")
        root.after(100, poll)

    threading.Thread(target=load, daemon=True).start(); poll(); root.mainloop()

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        try:
            import cv2, PIL.ImageTk, customtkinter, ui
            from vieneu import Vieneu
            t = Vieneu()
            p = os.path.join(tempfile.gettempdir(), "self.wav")
            speak(t, "Xin chào.", t.list_preset_voices()[0][1], p)
            assert len(decode(p))
        except Exception:
            open(os.path.join(BASE, "selftest.log"), "w", encoding="utf-8").write(traceback.format_exc())
            sys.exit(1)
    else:
        main()
