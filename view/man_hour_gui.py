import customtkinter as ctk
from tkinter import messagebox


class ManHourGUI(ctk.CTk):
    def __init__(self, controller):
        super().__init__()

        self.controller = controller
        self.input_file = None

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("سیستم محاسبه نفر-ساعت تولید")
        self.geometry("480x580")
        self.resizable(False, False)

        self._build_ui()

    def _build_ui(self):
        frame = ctk.CTkFrame(self, corner_radius=12)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(
            frame,
            text="محاسبه نفر-ساعت و بهره‌وری تولید",
            font=ctk.CTkFont(size=18, weight="bold")
        ).pack(pady=20)

        self.staff_entry = self._input(frame, "تعداد کل نفرات")
        self.real_production_entry = self._input(frame, "تولید واقعی")
        self.factor_entry = self._input(frame, "ضریب تولید")
        self.profit_entry = self._input(frame, "سود کارخانه (مثلاً 600)")

        ctk.CTkButton(
            frame,
            text="انتخاب فایل اکسل مرخصی‌ها",
            command=self.controller.select_file,
            height=40
        ).pack(pady=12)

        ctk.CTkButton(
            frame,
            text="محاسبه و تولید خروجی اکسل",
            command=self.controller.run_calculation,
            height=45
        ).pack(pady=20)

    def _input(self, parent, label_text):
        ctk.CTkLabel(parent, text=label_text).pack(pady=(10, 2))
        entry = ctk.CTkEntry(parent, width=260)
        entry.pack()
        return entry

    def get_inputs(self):
        try:
            return {
                "staff_count": int(self.staff_entry.get()),
                "real_production": float(self.real_production_entry.get()),
                "production_factor": float(self.factor_entry.get()),
                "factory_profit": float(self.profit_entry.get())
            }
        except ValueError:
            self.show_error("لطفاً تمام مقادیر عددی را صحیح وارد کنید")
            return None

    def set_input_file(self, file_path):
        self.input_file = file_path
        self.show_message("فایل با موفقیت انتخاب شد")

    def show_message(self, text):
        messagebox.showinfo("پیام", text)

    def show_error(self, text):
        messagebox.showerror("خطا", text)
