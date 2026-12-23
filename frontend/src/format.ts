const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const rateFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });
const clockFormat = new Intl.DateTimeFormat(undefined, { timeStyle: "medium" });
const windowFormat = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "medium",
  timeZone: "UTC",
});

export function formatNumber(value: number) {
  return value > 0 && value < 0.01 ? `<${numberFormat.format(0.01)}` : numberFormat.format(value);
}

export function formatRate(value: number) {
  return value > 0 && value < 0.001 ? `<${rateFormat.format(0.001)}` : rateFormat.format(value);
}

export const formatClock = (epoch: number) => clockFormat.format(epoch);

export function formatWindow(startedAt: number, endedAt: number) {
  return `${windowFormat.formatRange(startedAt, endedAt)} UTC`;
}
