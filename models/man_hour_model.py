import pandas as pd
import jdatetime


class ManHourModel:
    def __init__(
        self,
        file_path,
        staff_count,
        real_production,
        production_factor,
        factory_profit=600
    ):
        self.staff_count = staff_count
        self.real_production = real_production
        self.production_factor = production_factor
        self.factory_profit = factory_profit

        # مقدار تولید ضریبی (محاسبه‌ای)
        self.weighted_production = real_production * production_factor

        self.data = pd.read_excel(file_path, header=None)
        self.data.columns = ["Date", "LeaveTime"]

    def _leave_to_hours(self, time_str):
        h, m = map(int, time_str.split(":"))
        return h + m / 60

    def _work_hours(self, jalali_date):
        day = jalali_date.weekday()
        if day == 6:      # جمعه
            return 0
        if day == 5:      # پنجشنبه
            return 4
        return 8           # شنبه تا چهارشنبه

    def process_data(self):
        rows = []

        total_possible = 0
        total_leave = 0

        for _, row in self.data.iterrows():
            jalali_date = jdatetime.datetime.strptime(
                str(row["Date"]), "%Y/%m/%d"
            )

            work_hours = self._work_hours(jalali_date)
            possible_man_hours = self.staff_count * work_hours

            leave_man_hours = self._leave_to_hours(row["LeaveTime"])
            attendance_man_hours = possible_man_hours - leave_man_hours

            efficiency = 0
            if attendance_man_hours > 0:
                efficiency = (
                    (
                        (self.production_factor - attendance_man_hours)
                        * self.factory_profit
                        - self.weighted_production
                    )
                    / attendance_man_hours
                )

            total_possible += possible_man_hours
            total_leave += leave_man_hours

            rows.append({
                "Date": jalali_date.strftime("%Y/%m/%d"),
                "WorkHours": work_hours,
                "TotalPossibleManHours": possible_man_hours,
                "LeaveManHours": leave_man_hours,
                "AttendanceManHours": attendance_man_hours,
                "Efficiency": efficiency
            })

        summary = {
            "TotalPossibleManHours": total_possible,
            "TotalLeaveManHours": total_leave,
            "TotalAttendanceManHours": total_possible - total_leave,
            "ProductionFactor": self.production_factor,
            "RealProduction": self.real_production,
            "WeightedProduction": self.weighted_production
        }

        return pd.DataFrame(rows), summary
