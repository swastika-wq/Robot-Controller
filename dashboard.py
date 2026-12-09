import base64
import threading
import time
import tkinter as tk

import cv2 as cv

import robotcontrol as rc


# ============================================================
# DASHBOARD (live video + control buttons in one window)
# ============================================================

VIDEO_WIDTH = 760           # displayed video width in pixels
VIDEO_REFRESH_MS = 40       # ~25 fps
KEYS_ON_TEXT = "KEYS ON: W A S D / arrows drive, Space = stop"
KEYS_OFF_TEXT = "TYPING in a box - press Enter or Esc (or click away) to drive with keys"
PAGE_MIN_W = 1000           # below this window size the page scrolls
PAGE_MIN_H = 640
TELEMETRY_REFRESH_MS = 250

BG = "#14181f"
PANEL = "#1c222c"
FG = "#e6e9ef"
MUTED = "#8b94a3"
ACCENT = "#3b82f6"
GREEN = "#22c55e"
RED = "#ef4444"
AMBER = "#f59e0b"


def open_control_window():

    root = tk.Tk()

    root.title("Multi-Robot Warehouse Dashboard")
    root.configure(bg=BG)
    root.minsize(760, 480)

    # Fit the window to the screen instead of forcing a fixed large size.
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    win_w = min(1280, int(screen_w * 0.94))
    win_h = min(780, int(screen_h * 0.86))
    root.geometry(
        f"{win_w}x{win_h}+{(screen_w - win_w) // 2}+{max(0, (screen_h - win_h) // 3)}"
    )

    status_var = tk.StringVar(value="Ready.")
    robot_id_var = tk.StringVar(value=str(rc.DEFAULT_ROBOT_ID))
    goto_var = tk.StringVar(value=str(rc.PRINT_GOAL_ID))
    pallet_var = tk.StringVar(value=str(rc.PALLET_IDS[0]))
    push_target_var = tk.StringVar(value=str(rc.PRINT_GOAL_ID))
    duration_var = tk.StringVar(value="0.4")
    diag_var = tk.BooleanVar(value=True)
    address_var = tk.StringVar(value=rc.ESP32_URL.replace("http://", ""))

    robot_pose_var = tk.StringVar(value="--")
    goal_pose_var = tk.StringVar(value="--")
    link_var = tk.StringVar(value="ESP32: unknown")
    busy_var = tk.StringVar(value="IDLE")
    battery_var = tk.StringVar(value="-- V")
    battery_pct_var = tk.StringVar(value="Battery: no data")

    busy = {"value": False}

    # --------------------------------------------------------
    # Helpers
    # --------------------------------------------------------

    def get_robot_id():
        try:
            return int(robot_id_var.get())
        except ValueError:
            return rc.DEFAULT_ROBOT_ID

    def set_status(message):
        print(f"[STATUS] {message}")

        try:
            root.after(0, lambda: status_var.set(message))
        except (tk.TclError, RuntimeError):
            pass

    def run_background(function):

        if busy["value"]:
            set_status("Another command is running. Press STOP first.")
            return

        busy["value"] = True

        def worker():
            try:
                function()
            finally:
                busy["value"] = False

        threading.Thread(target=worker, daemon=True).start()

    def read_int(var, label):
        try:
            return int(var.get())
        except ValueError:
            set_status(f"{label} must be an integer.")
            return None

    # --------------------------------------------------------
    # Commands (same behaviour as the old text commands)
    # --------------------------------------------------------

    def cmd_goto(target_id=None):
        if target_id is None:
            target_id = read_int(goto_var, "Target ID")
            if target_id is None:
                return

        robot_id = get_robot_id()
        run_background(
            lambda: rc.goto_marker_worker(robot_id, target_id, set_status)
        )

    def cmd_push(pallet_id=None, target_id=None):
        if pallet_id is None:
            pallet_id = read_int(pallet_var, "Pallet ID")
        if target_id is None:
            target_id = read_int(push_target_var, "Push target ID")
        if pallet_id is None or target_id is None:
            return

        robot_id = get_robot_id()
        run_background(
            lambda: rc.push_pallet_worker(
                robot_id, pallet_id, target_id, set_status
            )
        )

    def cmd_stop():
        rc.navigation_cancel_event.set()
        robot_id = get_robot_id()

        # Always send stop at once, even if a command is running.
        threading.Thread(
            target=rc.send_stop, args=(robot_id,), daemon=True
        ).start()

        set_status("Stop command sent.")

    def cmd_ping():
        def job():
            ok = rc.ping_esp32()
            set_status("ESP32 reachable." if ok else "ESP32 ping failed.")
            try:
                root.after(
                    0,
                    lambda: (
                        link_var.set(
                            "ESP32: connected" if ok else "ESP32: unreachable"
                        ),
                        link_label.config(fg=GREEN if ok else RED)
                    )
                )
            except (tk.TclError, RuntimeError):
                pass

        run_background(job)

    def cmd_move(direction):
        try:
            duration = float(duration_var.get())
        except ValueError:
            set_status("Duration must be a number.")
            return

        robot_id = get_robot_id()
        direction = rc.MANUAL_DIRECTION_MAP.get(direction, direction)

        def manual_move():
            ok = rc.send_motion(
                robot_id, direction, rc.MOVE_SPEED, int(duration * 1000)
            )
            set_status(
                "Movement command acknowledged."
                if ok else "Movement command failed."
            )

        run_background(manual_move)

    def cmd_motor_test(left, right, name):
        robot_id = get_robot_id()

        def job():
            ok = rc.send_motor_test(robot_id, left, right, 800)
            set_status(
                f"Motor test: {name} ({'ok' if ok else 'FAILED'})"
            )

        run_background(job)

    def apply_address():
        if rc.set_esp32_address(address_var.get()):
            set_status(f"ESP32 address set to {rc.ESP32_URL}. Checking...")
            root.focus_set()
            check_link()

    def show_battery(status):
        """Update the battery widgets from an ESP32 /status dict."""

        battery_bar.delete("all")

        if not status or "battery_v" not in status:
            battery_var.set("-- V")
            battery_label.config(fg=MUTED)
            battery_pct_var.set("Battery: no data")
            return

        volts = float(status["battery_v"])
        pct = rc.battery_percent(volts)      # 8.4 V = 100 %
        low = bool(status.get("low_battery", False))

        if volts < 3.0:
            # Divider not connected (running on USB only).
            battery_var.set("USB / no battery")
            battery_label.config(fg=MUTED)
            battery_pct_var.set("Battery: not connected")
            return

        color = RED if (low or pct < 20) else AMBER if pct < 50 else GREEN

        battery_var.set(f"🔋 {volts:.2f} V  ({pct:.0f}%)")
        battery_label.config(fg=color)
        battery_pct_var.set(
            f"{volts:.2f} V of {rc.BATTERY_FULL_V:.1f} V  ~{pct:.0f}%"
            + ("   LOW - MOTORS CUT OFF" if low else "")
        )

        width = max(battery_bar.winfo_width(), 10)
        battery_bar.create_rectangle(
            0, 0, width * pct / 100.0, 14, fill=color, outline=""
        )

    def check_link():
        """Read /status in the background and update link + battery."""

        def job():
            status = rc.esp32_status()
            ok = status is not None

            def update():
                link_var.set(
                    "ESP32: connected" if ok else "ESP32: unreachable"
                )
                link_label.config(fg=GREEN if ok else RED)
                show_battery(status)

            try:
                root.after(0, update)
            except (tk.TclError, RuntimeError):
                pass

        threading.Thread(target=job, daemon=True).start()

    def link_monitor():
        if rc.stop_event.is_set():
            return
        check_link()
        root.after(1000, link_monitor)

    def close_window():

        rc.navigation_cancel_event.set()
        rc.stop_event.set()
        rc.continuous_pose_send = False

        try:
            rc.send_stop(get_robot_id())
        except Exception:
            pass

        root.destroy()

    def submit_text(event=None):
        """Optional text console, supports the original commands."""

        raw = console_entry.get().strip().lower()
        console_entry.delete(0, tk.END)

        if not raw:
            return

        parts = raw.split()
        command = parts[0]

        try:
            if command in ("q", "quit", "exit"):
                close_window()
            elif command == "goto" and len(parts) == 2:
                cmd_goto(int(parts[1]))
            elif command == "push" and len(parts) in (2, 3):
                cmd_push(
                    int(parts[1]),
                    int(parts[2]) if len(parts) == 3 else rc.PRINT_GOAL_ID
                )
            elif command in ("stop", "x"):
                cmd_stop()
            elif command == "ping":
                cmd_ping()
            elif command in ("f", "b", "l", "r"):
                if len(parts) >= 2:
                    duration_var.set(str(float(parts[1])))
                cmd_move(command)
            else:
                set_status(
                    "Unknown command. Try: goto 7, push 4 7, "
                    "f, b, l, r, x, ping, q"
                )
        except ValueError:
            set_status("Invalid number in command.")

    # --------------------------------------------------------
    # Widget factories
    # --------------------------------------------------------

    def panel(parent, title):
        frame = tk.Frame(parent, bg=PANEL, padx=12, pady=10)
        frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            frame, text=title.upper(), bg=PANEL, fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=(0, 6))
        return frame

    def button(parent, text, command, color=ACCENT, **grid):
        b = tk.Button(
            parent, text=text, command=command,
            bg=color, fg="white", activebackground=color,
            activeforeground="white", relief=tk.FLAT, bd=0,
            font=("Segoe UI", 10, "bold"), cursor="hand2",
            padx=10, pady=8
        )
        if grid:
            b.grid(sticky="nsew", padx=3, pady=3, **grid)
        return b

    def entry(parent, var, width=6):
        return tk.Entry(
            parent, textvariable=var, width=width,
            font=("Consolas", 12), justify="center",
            bg="#0f131a", fg=FG, insertbackground=FG,
            relief=tk.FLAT, highlightthickness=1,
            highlightbackground="#2a3342", highlightcolor=ACCENT
        )

    def label(parent, text, **kw):
        return tk.Label(
            parent, text=text, bg=PANEL, fg=kw.pop("fg", FG),
            font=kw.pop("font", ("Segoe UI", 10)), **kw
        )

    # --------------------------------------------------------
    # Layout: video on the left, controls on the right
    # --------------------------------------------------------

    header = tk.Frame(root, bg=BG)
    header.pack(fill=tk.X, padx=14, pady=(12, 6))

    tk.Label(
        header, text="Warehouse Robot Dashboard", bg=BG, fg=FG,
        font=("Segoe UI", 16, "bold")
    ).pack(side=tk.LEFT)

    busy_label = tk.Label(
        header, textvariable=busy_var, bg=BG, fg=GREEN,
        font=("Segoe UI", 10, "bold")
    )
    busy_label.pack(side=tk.RIGHT)

    battery_label = tk.Label(
        header, textvariable=battery_var, bg=BG, fg=MUTED,
        font=("Segoe UI", 12, "bold")
    )
    battery_label.pack(side=tk.RIGHT, padx=(0, 20))

    link_label = tk.Label(
        header, textvariable=link_var, bg=BG, fg=MUTED,
        font=("Segoe UI", 10)
    )
    link_label.pack(side=tk.RIGHT, padx=20)

    tk.Checkbutton(
        header, text="Diagnostics on video", variable=diag_var,
        bg=BG, fg=FG, selectcolor=PANEL, activebackground=BG,
        activeforeground=FG, font=("Segoe UI", 9)
    ).pack(side=tk.RIGHT, padx=(0, 10))

    button(header, "STOP", cmd_stop, color=RED).pack(
        side=tk.RIGHT, padx=(0, 14))

    # The whole dashboard scrolls (vertical + horizontal) when the window
    # is smaller than PAGE_MIN_W x PAGE_MIN_H. The window size is unchanged.
    page_outer = tk.Frame(root, bg=BG)
    page_outer.pack(fill=tk.BOTH, expand=True)
    page_outer.rowconfigure(0, weight=1)
    page_outer.columnconfigure(0, weight=1)

    page_canvas = tk.Canvas(page_outer, bg=BG, highlightthickness=0)
    page_vscroll = tk.Scrollbar(
        page_outer, orient="vertical", command=page_canvas.yview
    )
    page_hscroll = tk.Scrollbar(
        page_outer, orient="horizontal", command=page_canvas.xview
    )
    page_canvas.configure(
        yscrollcommand=page_vscroll.set, xscrollcommand=page_hscroll.set
    )
    page_canvas.grid(row=0, column=0, sticky="nsew")
    page_vscroll.grid(row=0, column=1, sticky="ns")
    page_hscroll.grid(row=1, column=0, sticky="ew")

    body = tk.Frame(page_canvas, bg=BG, padx=14, pady=6)
    page_window = page_canvas.create_window((0, 0), window=body, anchor="nw")

    def fit_page(event=None):
        width = max(page_canvas.winfo_width(), PAGE_MIN_W)
        height = max(page_canvas.winfo_height(), PAGE_MIN_H)
        page_canvas.itemconfig(page_window, width=width, height=height)
        page_canvas.configure(scrollregion=(0, 0, width, height))

    page_canvas.bind("<Configure>", fit_page)

    # ---- Video ----
    left = tk.Frame(body, bg=BG)
    left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # The holder has a fixed (not image-driven) size, so the window can
    # shrink; the video is scaled to fit it.
    video_holder = tk.Frame(left, bg="black")
    video_holder.pack(fill=tk.BOTH, expand=True)
    video_holder.pack_propagate(False)

    video_label = tk.Label(
        video_holder, bg="black", fg=MUTED, text="Waiting for camera...",
        font=("Segoe UI", 12)
    )
    video_label.place(relx=0.5, rely=0.5, anchor="center")

    status_bar = tk.Label(
        left, textvariable=status_var, bg=PANEL, fg="#7fb2ff",
        anchor="w", justify=tk.LEFT, wraplength=500,
        font=("Segoe UI", 10), padx=10, pady=8
    )
    status_bar.pack(fill=tk.X, pady=(8, 0))
    left.bind(
        "<Configure>",
        lambda e: status_bar.config(wraplength=max(200, e.width - 24))
    )

    # ---- Controls ----
    right_outer = tk.Frame(body, bg=BG, width=340)
    right_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(14, 0))
    right_outer.pack_propagate(False)

    # Emergency stop stays visible at the bottom, never scrolled away.
    button(right_outer, "EMERGENCY STOP", cmd_stop, color=RED).pack(
        side=tk.BOTTOM, fill=tk.X, pady=(6, 0), ipady=6)

    right_canvas = tk.Canvas(right_outer, bg=BG, highlightthickness=0)
    right_scroll = tk.Scrollbar(
        right_outer, orient="vertical", command=right_canvas.yview
    )
    right_canvas.configure(yscrollcommand=right_scroll.set)
    right_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    right_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    right = tk.Frame(right_canvas, bg=BG)
    right_window = right_canvas.create_window((0, 0), window=right, anchor="nw")

    right.bind(
        "<Configure>",
        lambda e: right_canvas.configure(scrollregion=right_canvas.bbox("all"))
    )
    right_canvas.bind(
        "<Configure>",
        lambda e: right_canvas.itemconfig(right_window, width=e.width)
    )

    def over_controls(event):
        widget = root.winfo_containing(event.x_root, event.y_root)
        while widget is not None:
            if widget is right_outer:
                return True
            widget = widget.master
        return False

    def on_wheel(event):
        if event.num == 4:
            steps = -1
        elif event.num == 5:
            steps = 1
        else:
            steps = -1 if event.delta > 0 else 1

        controls_scrollable = right_canvas.yview() != (0.0, 1.0)

        if over_controls(event) and controls_scrollable:
            right_canvas.yview_scroll(steps, "units")
        elif event.state & 0x1:                      # Shift = sideways
            page_canvas.xview_scroll(steps * 3, "units")
        else:
            page_canvas.yview_scroll(steps * 3, "units")

    root.bind_all("<MouseWheel>", on_wheel, add="+")
    root.bind_all("<Button-4>", on_wheel, add="+")
    root.bind_all("<Button-5>", on_wheel, add="+")

    # Robot + telemetry
    p = panel(right, "Robot")
    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X)
    label(row, "Marker ID").pack(side=tk.LEFT)
    entry(row, robot_id_var).pack(side=tk.LEFT, padx=8)

    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X, pady=(8, 0))
    label(row, "ESP32").pack(side=tk.LEFT)
    address_entry = entry(row, address_var, 17)
    address_entry.pack(side=tk.LEFT, padx=8)
    button(row, "Set", lambda: apply_address()).pack(side=tk.LEFT)
    address_entry.bind("<Return>", lambda e: apply_address())

    label(p, "Robot pose (cm, deg)", fg=MUTED,
          font=("Segoe UI", 8)).pack(anchor="w", pady=(8, 0))
    tk.Label(p, textvariable=robot_pose_var, bg=PANEL, fg=GREEN,
             font=("Consolas", 10)).pack(anchor="w")
    label(p, "Goal pose (cm, deg)", fg=MUTED,
          font=("Segoe UI", 8)).pack(anchor="w", pady=(6, 0))
    tk.Label(p, textvariable=goal_pose_var, bg=PANEL, fg=AMBER,
             font=("Consolas", 10)).pack(anchor="w")

    label(p, "Battery", fg=MUTED,
          font=("Segoe UI", 8)).pack(anchor="w", pady=(6, 0))
    battery_bar = tk.Canvas(
        p, height=14, bg="#0f131a", highlightthickness=0
    )
    battery_bar.pack(fill=tk.X, pady=(2, 2))
    tk.Label(p, textvariable=battery_pct_var, bg=PANEL, fg=FG,
             font=("Consolas", 10)).pack(anchor="w")

    # Manual drive
    p = panel(right, "Manual drive")
    pad = tk.Frame(p, bg=PANEL)
    pad.pack()
    for c in range(3):
        pad.columnconfigure(c, minsize=64)

    button(pad, "▲ Fwd", lambda: cmd_move("f"), row=0, column=1)
    button(pad, "◀ Left", lambda: cmd_move("l"), row=1, column=0)
    button(pad, "■", cmd_stop, color=RED, row=1, column=1)
    button(pad, "Right ▶", lambda: cmd_move("r"), row=1, column=2)
    button(pad, "▼ Back", lambda: cmd_move("b"), row=2, column=1)

    row = tk.Frame(p, bg=PANEL)
    row.pack(pady=(8, 0))
    label(row, "Duration (s)").pack(side=tk.LEFT)
    duration_entry = entry(row, duration_var, 5)
    duration_entry.pack(side=tk.LEFT, padx=8)
    key_hint_var = tk.StringVar(value=KEYS_ON_TEXT)
    key_hint = tk.Label(
        p, textvariable=key_hint_var, bg=PANEL, fg=GREEN,
        font=("Segoe UI", 8, "bold"), wraplength=290, justify=tk.CENTER
    )
    key_hint.pack(pady=(6, 0))

    # Motor test (diagnostic)
    p = panel(right, "Motor test (raw wheels)")
    mt = tk.Frame(p, bg=PANEL)
    mt.pack()
    button(mt, "Left wheel ▲", lambda: cmd_motor_test(200, 0, "left wheel fwd"),
           color="#475569", row=0, column=0)
    button(mt, "Left wheel ▼", lambda: cmd_motor_test(-200, 0, "left wheel back"),
           color="#475569", row=1, column=0)
    button(mt, "Right wheel ▲", lambda: cmd_motor_test(0, 200, "right wheel fwd"),
           color="#475569", row=0, column=1)
    button(mt, "Right wheel ▼", lambda: cmd_motor_test(0, -200, "right wheel back"),
           color="#475569", row=1, column=1)

    # Navigation
    p = panel(right, "Go to marker")
    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X)
    label(row, "Target ID").pack(side=tk.LEFT)
    entry(row, goto_var).pack(side=tk.LEFT, padx=8)
    button(row, "GO", cmd_goto).pack(side=tk.RIGHT)

    # Push
    p = panel(right, "Push pallet")
    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X)
    label(row, "Pallet").pack(side=tk.LEFT)
    entry(row, pallet_var, 4).pack(side=tk.LEFT, padx=(6, 10))
    label(row, "Target").pack(side=tk.LEFT)
    entry(row, push_target_var, 4).pack(side=tk.LEFT, padx=6)
    button(row, "PUSH", cmd_push).pack(side=tk.RIGHT)

    # System
    p = panel(right, "System")
    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X)
    button(row, "Ping ESP32", cmd_ping, color="#475569").pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
    button(row, "Quit", close_window, color="#475569").pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))


    # Text console (original commands still work)
    p = panel(right, "Command console")
    console_entry = tk.Entry(
        p, font=("Consolas", 11), bg="#0f131a", fg=FG,
        insertbackground=FG, relief=tk.FLAT, highlightthickness=1,
        highlightbackground="#2a3342", highlightcolor=ACCENT
    )
    console_entry.pack(fill=tk.X)
    console_entry.bind("<Return>", submit_text)
    label(p, "goto 7 | push 4 7 | f/b/l/r [s] | x | ping | q",
          fg=MUTED, font=("Consolas", 8)).pack(anchor="w", pady=(4, 0))

    # --------------------------------------------------------
    # Keyboard shortcuts (ignored while typing in a text box)
    # --------------------------------------------------------

    # A tiny invisible widget that takes the keyboard focus whenever a
    # text box is finished with, so the drive keys work again.
    focus_sink = tk.Frame(root, width=1, height=1, bg=BG)
    focus_sink.place(x=0, y=0)

    def leave_text_box(event=None):
        focus_sink.focus_force()
        key_hint_var.set(KEYS_ON_TEXT)
        key_hint.config(fg=GREEN)
        return "break"

    def on_key(event):
        if isinstance(event.widget, tk.Entry):
            return

        key = event.keysym.lower()
        mapping = {
            "w": "f", "up": "f", "s": "b", "down": "b",
            "a": "l", "left": "l", "d": "r", "right": "r"
        }

        if key in mapping:
            cmd_move(mapping[key])
        elif key == "space":
            cmd_stop()

    root.bind_all("<Key>", on_key)

    def on_enter_pressed(event):
        # Enter / Esc finish every text box except the command console
        # (Esc still leaves that one so a command can be typed again).
        if event.widget is console_entry and event.keysym != "Escape":
            return None
        return leave_text_box()

    for sequence in ("<Return>", "<KP_Enter>", "<Escape>"):
        root.bind_class("Entry", sequence, on_enter_pressed, add="+")

    def entry_focus_in(event):
        key_hint_var.set(KEYS_OFF_TEXT)
        key_hint.config(fg=AMBER)

    root.bind_class("Entry", "<FocusIn>", entry_focus_in, add="+")

    # Clicking anywhere that is not a text box also leaves the box.
    def on_click(event):
        if not isinstance(event.widget, tk.Entry):
            leave_text_box()

    root.bind_all("<Button-1>", on_click, add="+")

    # Start with the keys active, not inside a text box.
    root.after(200, leave_text_box)

    # --------------------------------------------------------
    # Live video refresh
    # --------------------------------------------------------

    video_state = {"image": None}
    diag_state = {"t": 0.0, "result": ("info", "Starting...", [])}

    def refresh_video():

        if rc.stop_event.is_set():
            close_window()
            return

        with rc.frame_lock:
            frame = None if rc.latest_frame is None else rc.latest_frame
            markers = dict(rc.detected_markers)

        if frame is not None:
            frame = rc.annotate_frame(frame, markers)

            h, w = frame.shape[:2]
            avail_w = max(video_holder.winfo_width() - 4, 240)
            avail_h = max(video_holder.winfo_height() - 4, 180)
            scale = min(avail_w / float(w), avail_h / float(h))
            frame = cv.resize(
                frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv.INTER_AREA
            )

            if diag_var.get():
                now = time.time()

                if now - diag_state["t"] > 0.4:
                    diag_state["t"] = now
                    diag_state["result"] = rc.diagnose(
                        get_robot_id(), busy["value"]
                    )

                level, text, findings = diag_state["result"]
                frame = rc.draw_diagnostics(frame, (level, text), findings)

            ok, buffer = cv.imencode(
                ".png", frame, [cv.IMWRITE_PNG_COMPRESSION, 1]
            )

            if ok:
                photo = tk.PhotoImage(
                    data=base64.b64encode(buffer.tobytes())
                )
                video_label.config(image=photo, text="")
                video_state["image"] = photo   # keep a reference

        root.after(VIDEO_REFRESH_MS, refresh_video)

    def refresh_telemetry():

        robot = rc.get_latest_pose(get_robot_id())
        goal = rc.get_latest_pose(rc.PRINT_GOAL_ID)

        def fmt(p):
            if p is None:
                return "not visible"
            return f"x={p['x']:.1f} y={p['y']:.1f} th={p['theta']:.0f}"

        robot_pose_var.set(fmt(robot))
        goal_pose_var.set(fmt(goal))

        is_busy = busy["value"]
        busy_var.set("● BUSY" if is_busy else "● IDLE")
        busy_label.config(fg=AMBER if is_busy else GREEN)

        root.after(TELEMETRY_REFRESH_MS, refresh_telemetry)

    root.protocol("WM_DELETE_WINDOW", close_window)

    refresh_video()
    refresh_telemetry()
    link_monitor()

    root.mainloop()



# ============================================================
# MAIN
# ============================================================

def main():

    print("======================================")
    print(" MULTI-ROBOT WAREHOUSE CONTROLLER")
    print("======================================")

    print("[SYSTEM] Robot ID:", rc.DEFAULT_ROBOT_ID)
    print("[SYSTEM] ESP32:", rc.ESP32_URL)
    print("[SYSTEM] Map:", rc.MAP_SIZE_MM)
    print(
        "[SYSTEM] rc.REVERSE_FRONT =", rc.REVERSE_FRONT,
        "(f/b swapped and heading turned 180 deg)" if rc.REVERSE_FRONT
        else "(original front)"
    )

    threads = [
        threading.Thread(target=worker, daemon=True)
        for worker in (
            rc.camera_worker,
            rc.pose_stream_worker
        )
    ]

    for thread in threads:
        thread.start()

    try:
        open_control_window()

    finally:

        rc.navigation_cancel_event.set()
        rc.continuous_pose_send = False
        rc.stop_event.set()

        try:
            rc.send_stop(rc.DEFAULT_ROBOT_ID)
        except Exception:
            pass

        for thread in threads:
            thread.join(timeout=2)

        cv.destroyAllWindows()

        print("[SYSTEM] Controller closed.")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()