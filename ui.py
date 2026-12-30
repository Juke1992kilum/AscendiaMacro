import queue
import tkinter as tk
from tkinter import messagebox, ttk

from main import BossTracker


class BossTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Boss Skull Tracker")
        self.root.resizable(False, False)
        self.tracker = None
        self.status_queue = queue.Queue()
        self._build_gui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.check_worker)

    def _build_gui(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.grid()

        ttk.Label(
            outer,
            text="Boss Skull Tracker",
            font=("TkDefaultFont", 14, "bold")
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

        ttk.Label(
            outer,
            text="Desired skull position relative to screen center"
        ).grid(row=1, column=0, columnspan=4, sticky="w")

        self.x_var = tk.StringVar(value="0")
        self.y_var = tk.StringVar(value="0")
        self.deadzone_var = tk.StringVar(value="10")

        ttk.Label(outer, text="X offset").grid(
            row=2, column=0, sticky="w", pady=4
        )
        ttk.Entry(outer, textvariable=self.x_var, width=9).grid(
            row=2, column=1, sticky="w"
        )

        ttk.Label(outer, text="Y offset").grid(
            row=2, column=2, sticky="w", padx=(12, 0)
        )
        ttk.Entry(outer, textvariable=self.y_var, width=9).grid(
            row=2, column=3, sticky="w"
        )

        ttk.Label(outer, text="Deadzone").grid(
            row=3, column=0, sticky="w", pady=4
        )
        ttk.Entry(outer, textvariable=self.deadzone_var, width=9).grid(
            row=3, column=1, sticky="w"
        )

        ttk.Button(
            outer,
            text="Apply settings",
            command=self.apply_settings
        ).grid(
            row=3, column=2, columnspan=2,
            sticky="ew", padx=(12, 0)
        )

        self.status_var = tk.StringVar(value="Stopped")
        self.detail_var = tk.StringVar(value="No target detected")

        ttk.Label(outer, textvariable=self.status_var).grid(
            row=4, column=0, columnspan=4,
            sticky="w", pady=(12, 4)
        )
        ttk.Label(outer, textvariable=self.detail_var).grid(
            row=5, column=0, columnspan=4,
            sticky="w", pady=(0, 8)
        )

        self.start_button = ttk.Button(
            outer, text="Start", command=self.start
        )
        self.start_button.grid(
            row=6, column=0, columnspan=2,
            sticky="ew", padx=(0, 4)
        )

        self.stop_button = ttk.Button(
            outer, text="Stop", command=self.stop, state="disabled"
        )
        self.stop_button.grid(
            row=6, column=2, columnspan=2,
            sticky="ew", padx=(4, 0)
        )

        ttk.Label(
            outer,
            text=(
                "Positive X = skull right of center.\n"
                "Positive Y = skull below center.\n"
                "Stop releases all movement keys."
            ),
            foreground="#666666"
        ).grid(row=7, column=0, columnspan=4, sticky="w", pady=(10, 0))

    def read_settings(self):
        try:
            x = int(self.x_var.get())
            y = int(self.y_var.get())
            deadzone = int(self.deadzone_var.get())
            if deadzone < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid settings",
                "Offsets must be whole numbers. Deadzone must be zero or greater."
            )
            return None
        return x, y, deadzone

    def apply_settings(self):
        settings = self.read_settings()
        if settings is None:
            return False

        if self.tracker:
            self.tracker.update_settings(*settings)

        self.status_var.set("Settings applied")
        return True

    def start(self):
        if self.tracker and self.tracker.running:
            return

        settings = self.read_settings()
        if settings is None:
            return

        try:
            tracker = BossTracker(status_callback=self.update_status)
            tracker.update_settings(*settings)
        except Exception as exc:
            messagebox.showerror("Start error", str(exc))
            return

        self.tracker = tracker
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set("Starting...")

        try:
            tracker.start()
        except Exception as exc:
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            messagebox.showerror("Start error", str(exc))
            return

        self.status_var.set("Running")

    def stop(self):
        if self.tracker:
            self.tracker.stop()

        self.status_var.set("Stopping...")
        self.detail_var.set("Releasing movement keys...")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")

    def update_status(self, message):
        self.status_queue.put(message)

    def check_worker(self):
        while True:
            try:
                message = self.status_queue.get_nowait()
            except queue.Empty:
                break

            self.detail_var.set(message)
            if message.startswith("Stopped"):
                self.status_var.set("Stopped")
            elif message.startswith("Error"):
                self.status_var.set("Error")
            elif message.startswith(("Tracking", "Verifying", "Target lost", "Searching")):
                self.status_var.set("Running")

        if self.tracker and not self.tracker.running:
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")

        self.root.after(100, self.check_worker)

    def close(self):
        if self.tracker:
            self.tracker.stop()
        self.root.destroy()


def main():
    root = tk.Tk()

    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass

    BossTrackerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
