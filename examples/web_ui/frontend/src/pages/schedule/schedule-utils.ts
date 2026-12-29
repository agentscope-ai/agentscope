import { CronDate } from 'cron-parser';
import { format } from 'date-fns';

/** Convert picker date/time in the task's zone, rejecting gaps and choosing the first fold. */
export function getScheduleStartAt(date: Date, time: string, timezone: string): string {
	if (!/^([01]\d|2[0-3]):[0-5]\d$/.test(time)) {
		throw new Error('Invalid start time. Please enter a time in HH:mm format.');
	}
	const local = `${format(date, 'yyyy-MM-dd')}T${time}:00.000`;
	const parsed = new CronDate(local, timezone);
	const wallTime = Date.parse(`${local}Z`);
	// Sample both sides of a transition, including non-hour offset changes.
	// Date objects prevent CronDate from treating timestamp zero as missing.
	const day = 24 * 60 * 60 * 1000;
	const offsets = new Set(
		[-day, 0, day].map((delta) =>
			new CronDate(new Date(parsed.getTime() + delta), timezone).getUTCOffset(),
		),
	);
	const candidates = [...offsets]
		.map((offset) => new CronDate(new Date(wallTime - offset * 60 * 1000), timezone))
		.filter(
			(candidate) => candidate.getTime() + candidate.getUTCOffset() * 60 * 1000 === wallTime,
		);
	if (!candidates.length) {
		throw new Error(
			'The selected start time does not exist in the task time zone. Please choose another time.',
		);
	}
	return new Date(Math.min(...candidates.map((candidate) => candidate.getTime()))).toISOString();
}

/** Convert a picker date to the inclusive end of that day in the task's timezone. */
export function getScheduleEndAt(date: Date | undefined, timezone: string): string | undefined {
	if (!date) return undefined;
	// Preserve the calendar date selected in the browser, not its midnight instant.
	const end = new CronDate(format(date, 'yyyy-MM-dd'), timezone);
	end.setEndOfDay();
	return end.toDate().toISOString();
}

export interface ParsedSchedule {
	frequency: 'daily' | 'weekly' | 'monthly' | 'once' | 'custom';
	time: string; // HH:mm format, or the cron expression itself for custom
	weekday?: number; // 0-6 for weekly
	dayOfMonth?: number; // 1-31 for monthly
	date?: Date; // for once
}

const WEEKDAY_NAMES = ['sun', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat'];

/** Read a cron weekday field that selects a single day, where 0 and 7 are both Sunday. */
function parseWeekday(field: string): number | undefined {
	if (/^[0-7]$/.test(field)) return Number(field) % 7;
	const index = WEEKDAY_NAMES.indexOf(field.toLowerCase());
	return index === -1 ? undefined : index;
}

/**
 * Describe a cron expression by its frequency. Agents can create any 5-field
 * expression, so steps, ranges and lists that fit no simple frequency are
 * reported as custom instead of being read as their first number.
 */
export function parseCronExpression(cronExpression: string, startedAt: string): ParsedSchedule {
	const parts = cronExpression.trim().split(/\s+/);
	const custom: ParsedSchedule = { frequency: 'custom', time: parts.join(' ') };
	const isNumber = (field: string) => /^\d{1,2}$/.test(field);

	const [minute, hour, day, month, weekday] = parts;
	if (parts.length !== 5 || !isNumber(minute) || !isNumber(hour)) {
		return custom;
	}
	const time = `${hour.padStart(2, '0')}:${minute.padStart(2, '0')}`;

	if (day === '*' && month === '*') {
		if (weekday === '*') return { frequency: 'daily', time };
		const weekdayIndex = parseWeekday(weekday);
		return weekdayIndex === undefined
			? custom
			: { frequency: 'weekly', time, weekday: weekdayIndex };
	}

	if (weekday !== '*' || !isNumber(day)) {
		return custom;
	}

	if (month === '*') {
		return { frequency: 'monthly', time, dayOfMonth: Number(day) };
	}

	return isNumber(month) ? { frequency: 'once', time, date: new Date(startedAt) } : custom;
}

export function getFrequencyLabel(parsed: ParsedSchedule, t: (key: string) => string): string {
	switch (parsed.frequency) {
		case 'daily':
			return t('schedule.freqDaily');
		case 'weekly':
			return t('schedule.freqWeekly');
		case 'monthly':
			return t('schedule.freqMonthly');
		case 'once':
			return t('schedule.freqOnce');
		default:
			return t('schedule.freqCustom');
	}
}
