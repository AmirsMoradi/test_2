import pandas as pd
import jdatetime

class ManHourModel:
    def __init__(self, file_path):
        self.staff_count = 14
        self.real_production = 3000
        self.production_factor = 137.5
        self.factory_profit = 600

        self.data = pd.read_excel(file_path, header=None)
        self.data.columns = ["Date", "LeaveTime"]

    def _leave_to_hours(self, time_str):
        h, m = map(int, time_str.split(":"))
        return h + m / 60

    def _work_hours(self, jalali_date):
        day = jalali_date.weekday()
        if day == 6:
            return 0
        if day == 5:
            return 4
        return 8

    def process_data(self):
        rows = []
        total_leave = 0
        total_possible = 0

        weighted_production = self.real_production * self.production_factor

        for _, row in self.data.iterrows():
            jalali_date = jdatetime.datetime.strptime(str(row["Date"]), "%Y/%m/%d")
            work_hours = self._work_hours(jalali_date)

            leave_hours = self._leave_to_hours(row["LeaveTime"])
            leave_hours = min(leave_hours, work_hours)

            possible_man_hours = self.staff_count * work_hours
            attendance_man_hours = possible_man_hours - leave_hours

            if attendance_man_hours > 0:
                efficiency = ((weighted_production - attendance_man_hours) * self.factory_profit) / attendance_man_hours
            else:
                efficiency = 0

            total_leave += leave_hours
            total_possible += possible_man_hours

            rows.append({
                "Date": jalali_date.strftime("%Y/%m/%d"),
                "WorkHours": work_hours,
                "LeaveManHours": leave_hours,
                "TotalPossibleManHours": possible_man_hours,
                "AttendanceManHours": attendance_man_hours,
                "Efficiency": efficiency
            })

        summary = {
            "TotalPossibleManHours": total_possible,
            "TotalLeaveManHours": total_leave,
            "TotalAttendanceManHours": total_possible - total_leave,
            "WeightedProduction": weighted_production
        }

        return pd.DataFrame(rows), summary
