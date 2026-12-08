# UC Berkeley academic calendar, 2022-2025

Built by `scripts/build_calendar.py` from the official academic calendars of the
UC Berkeley Office of the Registrar (PDFs in `source_pdfs/`, 2021-22 through 2025-26).
To rebuild:

```bash
python scripts/build_calendar.py data/calendar
```

## `uc_berkeley_daily_calendar.csv`

One row per day from 2022-01-01 to 2025-12-31 (1,461 days).

| Column | Meaning |
|---|---|
| `date` | The day (YYYY-MM-DD) |
| `period` | One of `fall_term`, `spring_term`, `thanksgiving_break`, `winter_break`, `spring_break`, `summer_break` (see definitions below) |
| `phase` | Finer label within a term: `move_in_week`, `instruction`, `rrr_week` (reading/review week), `finals`; for breaks, the same as `period` |
| `term` | Semester name, e.g. `Fall 2023`; empty during winter and summer break |
| `in_session` | `True` during `fall_term` and `spring_term` |
| `is_campus_holiday` | UC "Academic and Administrative Holiday": the day campus is closed. When a holiday falls on a weekend, UC closes on a nearby weekday instead, so this is not always the holiday itself |
| `is_public_holiday` | The actual date of a US federal holiday (New Year's Day, MLK Day, Presidents' Day, Memorial Day, Juneteenth, July 4, Labor Day, Veterans Day, Thanksgiving, Christmas), even when it falls on a weekend |
| `day_of_week` | `Monday` ... `Sunday` |
| `is_weekend` | `True` on Saturday and Sunday |
| `academic_year` | e.g. `2022-23` for August 2022 to July 2023 |

**Which holiday column to use?** For police or traffic data, `is_public_holiday` is usually
the better choice, since activity changes on the holiday itself (e.g. Christmas Day 2022, a
Sunday, is only in `is_public_holiday`). `is_campus_holiday` describes when campus is closed.

### Period definitions

- `fall_term` / `spring_term`: from "Semester Begins" (start of move-in week) to "Semester
  Ends" (last day of finals), excluding the breaks below.
- `thanksgiving_break`: Wednesday to Sunday of Thanksgiving week.
- `spring_break`: Saturday before Spring Recess to the Sunday after it (9 days).
- `winter_break`: day after the fall semester ends to the day before the spring semester begins.
- `summer_break`: day after the spring semester ends to the day before the fall semester
  begins. Summer sessions run during this time (late May to mid-August), so some students
  are still in Berkeley.

## `uc_berkeley_semesters.csv`

One row per semester with the key registrar dates: `semester_begins`, `instruction_begins`,
`rrr_start`, `finals_start`, `semester_ends`.

## Notes

- Only 2022-2025 is covered. Earlier years would need more registrar PDFs, and 2020-21
  should be used with care because instruction was mostly remote during COVID-19.
- All 60 semester dates and 55 campus holidays were checked against the PDFs.
