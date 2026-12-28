import base64
import gc
import queue
import threading
import time
import tkinter as tk

import cv2 as cv

import robotcontrol as rc
import planner

# ============================================================
# DASHBOARD (live video + control buttons in one window)
# ============================================================

VIDEO_REFRESH_MS = 40       # ~25 fps
KEYS_ON_TEXT = "KEYS ON: W A S D / arrows drive, Space = stop"
KEYS_OFF_TEXT = "TYPING in a box - press Enter or Esc (or click away) to drive with keys"
PAGE_MIN_W = 1000           # below this window size the page scrolls
PAGE_MIN_H = 640
TELEMETRY_REFRESH_MS = 250
STATUS_DRAIN_MS = 100

# If the camera image stops changing for this long, the frame is treated
# as stale: an overlay is drawn and all robots are stopped (once).
CAMERA_STALE_S = 1.5
CAMERA_WATCHDOG_STOPS_ROBOTS = True

BG = "#14181f"
PANEL = "#1c222c"
FG = "#e6e9ef"
MUTED = "#8b94a3"
ACCENT = "#3b82f6"
GREEN = "#22c55e"
RED = "#ef4444"
AMBER = "#f59e0b"

# Worker threads never touch Tk. They only put messages on this queue,
# and the main thread drains it (see drain_status below).
status_queue = queue.Queue()


def set_status(message, robot_id=None):
    """Thread-safe: print and queue a status message (no Tk calls)."""

    print(f"[STATUS] {'' if robot_id is None else f'R{robot_id}: '}{message}")
    status_queue.put((robot_id, message))


def status_for(robot_id):
    return lambda message: set_status(message, robot_id)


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

    status_var = tk.StringVar(value="Ready. Searching for robots...")
    duration_var = tk.StringVar(value="0.4")
    diag_var = tk.BooleanVar(value=True)
    view_var = tk.IntVar(value=rc.DEFAULT_ROBOT_ID)   # robot shown in detail
    address_var = tk.StringVar(value="")
    const_var = tk.BooleanVar(value=rc.CONSTANT_SPEED)

    use_vars = {rid: tk.BooleanVar(value=True) for rid in rc.ROBOT_IDS}
    target_vars = {
        rid: tk.StringVar(value=str(rc.DEFAULT_TARGETS[rid]))
        for rid in rc.ROBOT_IDS
    }
    pallet_vars = {
        rid: tk.StringVar(value=str(rc.DEFAULT_PALLETS[rid]))
        for rid in rc.ROBOT_IDS
    }
    info_vars = {rid: tk.StringVar(value="searching...") for rid in rc.ROBOT_IDS}
    info_labels = {}

    robot_pose_var = tk.StringVar(value="--")
    goal_pose_var = tk.StringVar(value="--")
    link_var = tk.StringVar(value="Robots: 0 connected")
    busy_var = tk.StringVar(value="IDLE")
    battery_var = tk.StringVar(value="-- V")
    battery_pct_var = tk.StringVar(value="Battery: no data")

    busy = {rid: False for rid in rc.ROBOT_IDS}
    messages = {}               # robot_id -> latest status text
    state = {"closing": False}

    # --------------------------------------------------------
    # Helpers
    # --------------------------------------------------------

    def get_robot_id():
        return view_var.get()

    def drain_status():
        """Runs on the main thread: apply queued status messages."""

        if state["closing"]:
            return

        changed = False

        try:
            while True:
                robot_id, message = status_queue.get_nowait()

                if robot_id is None:
                    messages.clear()
                    status_var.set(message)
                    changed = False
                else:
                    messages[robot_id] = message
                    changed = True
        except queue.Empty:
            pass

        if changed:
            status_var.set("\n".join(
                f"Robot {rid}: {text}"
                for rid, text in sorted(messages.items())
            ))

        root.after(STATUS_DRAIN_MS, drain_status)

    def selected():
        """Ticked robots that are connected and free."""

        online = rc.connected_robots()
        ready = []

        for rid in rc.ROBOT_IDS:
            if not use_vars[rid].get():
                continue

            if rid not in online:
                set_status("not connected, skipped.", rid)
            elif busy[rid]:
                set_status("busy. Press STOP first.", rid)
            else:
                ready.append(rid)

        if not ready:
            set_status("No ticked robot is connected and free.")

        return ready

    def run_background(robot_id, function):
        busy[robot_id] = True

        def worker():
            try:
                function()
            finally:
                busy[robot_id] = False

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

    def start_goto(assignments):
        """assignments: {robot_id: target_id}. All start together."""

        for rid in assignments:
            rc.cancel_events[rid].clear()
            busy[rid] = True
            set_status(f"planning route to marker {assignments[rid]}", rid)

        def planner_job():
            try:
                plans = rc.prepare_goto(assignments)
            except Exception as exc:
                for rid in assignments:
                    busy[rid] = False
                set_status(f"GO failed: {exc}")
                return

            for rid, (target, path) in plans.items():
                if rc.cancel_events[rid].is_set():
                    busy[rid] = False
                    continue

                run_background(
                    rid,
                    lambda rid=rid, target=target, path=path:
                        rc.goto_marker_worker(
                            rid, target, path, status_for(rid)
                        )
                )

        threading.Thread(target=planner_job, daemon=True).start()

    def cmd_goto(robot_id=None, target_id=None):
        if robot_id is not None:
            if busy.get(robot_id, True):
                set_status(f"Robot {robot_id} is unknown or busy.")
            else:
                start_goto({robot_id: target_id})
            return

        assignments = {}

        for rid in selected():
            target = read_int(target_vars[rid], f"Target of robot {rid}")
            if target is None:
                return
            assignments[rid] = target

        if assignments:
            start_goto(assignments)

    def start_push(assignments):
        """assignments: {robot_id: (pallet_id, target_id)}."""

        try:
            rc.check_push(assignments)
        except RuntimeError as exc:
            set_status(str(exc))
            return False

        for rid, (pallet, target) in assignments.items():
            rc.cancel_events[rid].clear()
            run_background(
                rid,
                lambda rid=rid, pallet=pallet, target=target:
                    rc.push_pallet_worker(
                        rid, pallet, target, status_for(rid)
                    )
            )

        return True

    def cmd_push(robot_id=None, pallet_id=None, target_id=None):
        if robot_id is not None:
            if busy.get(robot_id, True):
                set_status(f"Robot {robot_id} is unknown or busy.")
            else:
                start_push({robot_id: (pallet_id, target_id)})
            return

        pushes, gotos = {}, {}

        for rid in selected():
            target = read_int(target_vars[rid], f"Target of robot {rid}")
            if target is None:
                return

            # The pallet is optional: an empty box means "just drive there".
            if not pallet_vars[rid].get().strip():
                gotos[rid] = target
                continue

            pallet = read_int(pallet_vars[rid], f"Pallet of robot {rid}")
            if pallet is None:
                return
            pushes[rid] = (pallet, target)

        targets = list(gotos.values()) + [t for _, t in pushes.values()]

        if len(set(targets)) != len(targets):
            set_status("Each robot needs a different target.")
            return

        if pushes and not start_push(pushes):
            return

        if gotos:
            start_goto(gotos)

    def send_stops():
        for rid in rc.connected_robots():
            threading.Thread(
                target=rc.send_stop, args=(rid,), daemon=True
            ).start()

    def cmd_stop(message="Stop sent to all robots."):
        """Always stops EVERY robot, ticked or not."""

        for rid in rc.ROBOT_IDS:
            rc.cancel_navigation(rid)

        send_stops()
        set_status(message)

    def cmd_ping():
        def job():
            results = [
                f"{rid} {'ok' if rc.ping_esp32(rid) else 'FAILED'}"
                for rid in rc.connected_robots()
            ]
            set_status("Ping: " + (", ".join(results) or "no robots connected"))

        threading.Thread(target=job, daemon=True).start()

    def cmd_move(direction):
        try:
            duration = float(duration_var.get())
        except ValueError:
            set_status("Duration must be a number.")
            return

        direction = rc.MANUAL_DIRECTION_MAP.get(direction, direction)

        for rid in selected():
            def manual_move(rid=rid):
                ok = rc.send_motion(
                    rid, direction, rc.MOVE_SPEED, int(duration * 1000)
                )
                set_status(
                    "movement acknowledged." if ok else "movement failed.", rid
                )

            run_background(rid, manual_move)

    def cmd_motor_test(left, right, name):
        for rid in selected():
            def job(rid=rid):
                ok = rc.send_motor_test(rid, left, right, 800)
                set_status(
                    f"motor test: {name} ({'ok' if ok else 'FAILED'})", rid
                )

            run_background(rid, job)

    def apply_address():
        rid = get_robot_id()

        if rc.set_esp32_address(rid, address_var.get()):
            set_status("address set. Checking...", rid)
            root.focus_set()

    def show_battery(status):
        """Update the battery widgets from an ESP32 /status dict."""

        battery_bar.delete("all")

        if not status or "battery_v" not in status:
            battery_var.set("-- V")
            battery_label.config(fg=MUTED)
            battery_pct_var.set("Battery: no data")
            return

        volts = float(status["battery_v"])
        pct = rc.battery_percent(volts)      # 6.2 V = 0 %, 8.4 V = 100 %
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
            f"{volts:.2f} V  (0% = {rc.BATTERY_EMPTY_V:.1f} V, "
            f"100% = {rc.BATTERY_FULL_V:.1f} V)  ~{pct:.0f}%"
            + ("   LOW - MOTORS CUT OFF" if low else "")
        )

        width = max(battery_bar.winfo_width(), 10)
        battery_bar.create_rectangle(
            0, 0, width * pct / 100.0, 14, fill=color, outline=""
        )

    def choose_view():
        address_var.set((rc.robot_url(get_robot_id()) or "").replace("http://", ""))

    def refresh_links():
        """Show what the background connection monitor knows."""

        if state["closing"]:
            return

        if rc.stop_event.is_set():
            return

        with rc.status_lock:
            urls = dict(rc.robot_urls)

        # /status merged with the faster UDP battery telemetry
        statuses = {}
        for rid in rc.ROBOT_IDS:
            merged = rc.merged_status(rid)
            if merged:
                statuses[rid] = merged

        for rid in rc.ROBOT_IDS:
            if rid in urls:
                text = urls[rid].replace("http://", "")
                volts = statuses.get(rid, {}).get("battery_v", 0)

                if volts >= 3.0:
                    text += f"  {volts:.1f} V"

                info_vars[rid].set(text)
                info_labels[rid].config(fg=GREEN)
            else:
                info_vars[rid].set("not connected")
                info_labels[rid].config(fg=RED)

        # Fill in the address box once the viewed robot is found.
        if not address_var.get() and root.focus_get() is not address_entry:
            choose_view()

        link_var.set(f"Robots: {len(urls)} connected")
        link_label.config(fg=GREEN if urls else RED)
        show_battery(statuses.get(get_robot_id()))

        root.after(1000, refresh_links)

    def close_window():
        """Idempotent. Leaves the mainloop; cleanup happens after it."""

        if state["closing"]:
            return

        state["closing"] = True

        for rid in rc.ROBOT_IDS:
            rc.cancel_navigation(rid)

        rc.stop_event.set()
        rc.continuous_pose_send = False

        # Drop the video image while the interpreter is still alive.
        try:
            video_label.config(image="")
        except tk.TclError:
            pass

        root.quit()             # main() then stops every robot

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
            elif command == "goto" and len(parts) == 1:
                cmd_goto()
            elif command == "goto" and len(parts) == 3:
                cmd_goto(int(parts[1]), int(parts[2]))
            elif command == "push" and len(parts) == 1:
                cmd_push()
            elif command == "push" and len(parts) == 3:
                cmd_goto(int(parts[1]), int(parts[2]))      # no pallet
            elif command == "push" and len(parts) == 4:
                cmd_push(int(parts[1]), int(parts[2]), int(parts[3]))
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
                    "Unknown command. Try: goto, goto 10 7, push 10 4 7, "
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
    right_outer = tk.Frame(body, bg=BG, width=360)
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

    # All robots
    p = panel(right, "Robots (tick the ones to control)")
    table = tk.Frame(p, bg=PANEL)
    table.pack(fill=tk.X)

    for column, title in enumerate(("Robot", "Target", "Pallet (opt)", "View")):
        label(table, title, fg=MUTED, font=("Segoe UI", 8)).grid(
            row=0, column=column, sticky="w", padx=3)

    for index, rid in enumerate(rc.ROBOT_IDS):
        line = 1 + index * 2
        tk.Checkbutton(
            table, text=str(rid), variable=use_vars[rid], bg=PANEL, fg=FG,
            selectcolor=BG, activebackground=PANEL, activeforeground=FG,
            font=("Segoe UI", 11, "bold")
        ).grid(row=line, column=0, sticky="w")
        entry(table, target_vars[rid], 4).grid(row=line, column=1, padx=3)
        entry(table, pallet_vars[rid], 4).grid(row=line, column=2, padx=3)
        tk.Radiobutton(
            table, variable=view_var, value=rid, command=choose_view,
            bg=PANEL, selectcolor=BG, activebackground=PANEL, fg=FG
        ).grid(row=line, column=3)
        info_labels[rid] = tk.Label(
            table, textvariable=info_vars[rid], bg=PANEL, fg=MUTED,
            font=("Consolas", 9))
        info_labels[rid].grid(row=line + 1, column=0, columnspan=4, sticky="w")

    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X, pady=(8, 0))
    row.columnconfigure(0, weight=1)
    row.columnconfigure(1, weight=1)
    button(row, "GO (all ticked)", cmd_goto, row=0, column=0)
    button(row, "PUSH (all ticked)", cmd_push, row=0, column=1)
    button(row, "STOP ALL", cmd_stop, color=RED, row=1, column=0, columnspan=2)

    # Details of the robot chosen under "View"
    p = panel(right, "Viewed robot")
    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X)
    label(row, "ESP32").pack(side=tk.LEFT)
    address_entry = entry(row, address_var, 17)
    address_entry.pack(side=tk.LEFT, padx=8)
    button(row, "Set", lambda: apply_address()).pack(side=tk.LEFT)
    address_entry.bind("<Return>", lambda e: apply_address())

    label(p, "Robot pose (cm, deg)", fg=MUTED,
          font=("Segoe UI", 8)).pack(anchor="w", pady=(8, 0))
    tk.Label(p, textvariable=robot_pose_var, bg=PANEL, fg=GREEN,
             font=("Consolas", 10)).pack(anchor="w")
    label(p, "Target pose (cm, deg)", fg=MUTED,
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
    p = panel(right, "Manual drive (all ticked)")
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

    # System
    p = panel(right, "System")
    row = tk.Frame(p, bg=PANEL)
    row.pack(fill=tk.X)
    button(row, "Ping robots", cmd_ping, color="#475569").pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
    button(row, "Quit", close_window, color="#475569").pack(
        side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

    def toggle_const():
        rc.set_constant_speed(const_var.get())
        set_status(
            "Constant speed (battery compensation) "
            + ("ON" if const_var.get() else "OFF") + " for all robots."
        )

    tk.Checkbutton(
        p, text="Constant speed (battery compensation)",
        variable=const_var, command=toggle_const,
        bg=PANEL, fg=FG, selectcolor=BG, activebackground=PANEL,
        activeforeground=FG, font=("Segoe UI", 9)
    ).pack(anchor="w", pady=(8, 0))

    # Text console (original commands still work)
    p = panel(right, "Command console")
    console_entry = tk.Entry(
        p, font=("Consolas", 11), bg="#0f131a", fg=FG,
        insertbackground=FG, relief=tk.FLAT, highlightthickness=1,
        highlightbackground="#2a3342", highlightcolor=ACCENT
    )
    console_entry.pack(fill=tk.X)
    console_entry.bind("<Return>", submit_text)
    label(p, "goto [10 7] | push [10 [4] 7] | f/b/l/r [s] | x | q",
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
    # Live video refresh (with camera-freeze watchdog)
    # --------------------------------------------------------

    video_state = {"image": None}
    diag_state = {"t": 0.0, "result": ("info", "Starting...", [])}
    cam_state = {
        "fingerprint": None,
        "changed_at": time.time(),
        "stale": False,
        "stopped": False,
    }

    def frame_fingerprint(frame):
        """Cheap hash of a subsampled frame; changes with sensor noise,
        stays identical when the camera stream is frozen."""

        return hash(frame[::40, ::40].tobytes())

    def update_camera_watchdog(frame):
        now = time.time()
        fingerprint = frame_fingerprint(frame)

        if fingerprint != cam_state["fingerprint"]:
            cam_state["fingerprint"] = fingerprint
            cam_state["changed_at"] = now

            if cam_state["stale"]:
                set_status("Camera image is live again.")

            cam_state["stale"] = False
            cam_state["stopped"] = False
            return

        if now - cam_state["changed_at"] > CAMERA_STALE_S:
            cam_state["stale"] = True

            if (
                CAMERA_WATCHDOG_STOPS_ROBOTS
                and not cam_state["stopped"]
                and any(busy.values())
            ):
                cam_state["stopped"] = True
                cmd_stop("CAMERA FROZEN - all robots stopped.")

    def refresh_video():

        if state["closing"]:
            return

        if rc.stop_event.is_set():
            close_window()
            return

        with rc.frame_lock:
            frame = None if rc.latest_frame is None else rc.latest_frame
            markers = dict(rc.detected_markers)

        if frame is not None:
            update_camera_watchdog(frame)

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
                        get_robot_id(), busy[get_robot_id()]
                    )

                level, text, findings = diag_state["result"]
                frame = rc.draw_diagnostics(frame, (level, text), findings)

            if cam_state["stale"]:
                frame = frame.copy()
                cv.putText(
                    frame, "CAMERA FROZEN / LOST", (12, 36),
                    cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3
                )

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

        if state["closing"]:
            return

        robot = rc.get_latest_pose(get_robot_id())
        try:
            goal = rc.get_latest_pose(int(target_vars[get_robot_id()].get()))
        except ValueError:
            goal = None

        def fmt(p):
            if p is None:
                return "not visible"
            return f"x={p['x']:.1f} y={p['y']:.1f} th={p['theta']:.0f}"

        robot_pose_var.set(fmt(robot))
        goal_pose_var.set(fmt(goal))

        is_busy = any(busy.values())
        count = sum(busy.values())
        busy_var.set(f"● BUSY ({count})" if is_busy else "● IDLE")
        busy_label.config(fg=AMBER if is_busy else GREEN)

        root.after(TELEMETRY_REFRESH_MS, refresh_telemetry)

    root.protocol("WM_DELETE_WINDOW", close_window)

    drain_status()
    refresh_video()
    refresh_telemetry()
    refresh_links()

    root.mainloop()

    # --------------------------------------------------------
    # Shutdown: free every Tk object HERE, on the main thread,
    # while the interpreter is still alive. This is what prevents the
    # "Variable.__del__ ... main thread is not in main loop" errors.
    # --------------------------------------------------------

    video_state["image"] = None
    use_vars.clear()
    target_vars.clear()
    pallet_vars.clear()
    info_vars.clear()
    info_labels.clear()

    # (Rebind the names: inside a function, locals().pop() only changes a
    # throw-away copy and would not release anything.)
    status_var = duration_var = diag_var = view_var = address_var = None
    robot_pose_var = goal_pose_var = link_var = busy_var = None
    battery_var = battery_pct_var = key_hint_var = const_var = None

    gc.collect()

    try:
        root.destroy()
    except tk.TclError:
        pass

    gc.collect()


# ============================================================
# MAIN
# ============================================================

def main():

    print("======================================")
    print(" MULTI-ROBOT WAREHOUSE CONTROLLER")
    print("======================================")

    print("[SYSTEM] Robot IDs:", rc.ROBOT_IDS)
    print("[SYSTEM] Map:", rc.MAP_SIZE_MM)
    print(f"[SYSTEM] UDP: commands -> robot port {rc.UDP_CMD_PORT}, "
          f"telemetry <- PC port {rc.UDP_TEL_PORT} "
          "(allow both in the Windows firewall)")
    print(f"[SYSTEM] Constant speed {'ON' if rc.CONSTANT_SPEED else 'OFF'}, "
          f"V_REF {rc.V_REF} V (applied on the robots, not in Python)")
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

    rc.start_discovery()

    try:
        open_control_window()

    finally:

        for rid in rc.ROBOT_IDS:
            rc.cancel_navigation(rid)

        rc.continuous_pose_send = False
        rc.stop_event.set()

        for rid in rc.connected_robots():
            rc.send_stop(rid)

        for thread in threads:
            thread.join(timeout=2)

        cv.destroyAllWindows()

        print("[SYSTEM] Controller closed.")


if __name__ == "__main__":
    main()