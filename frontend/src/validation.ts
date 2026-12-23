export function record(value: unknown, field: string): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${field} must be an object.`);
  }
  return value as Record<string, unknown>;
}

export function text(value: unknown, field: string): string {
  if (typeof value !== "string" || value.trim() === "") {
    throw new Error(`${field} must be a nonempty string.`);
  }
  return value;
}

export function nonnegative(value: unknown, field: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error(`${field} must be a finite, nonnegative number.`);
  }
  return value;
}

export function count(value: unknown, field: string): number {
  const number = nonnegative(value, field);
  if (!Number.isSafeInteger(number)) throw new Error(`${field} must be an integer.`);
  return number;
}

export function timestamp(value: unknown, field: string): number {
  const date = text(value, field);
  const time = Date.parse(date);
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/.test(date) || !Number.isFinite(time)) {
    throw new Error(`${field} must be an ISO timestamp with a time zone.`);
  }
  return time;
}

export function versionOne(value: unknown, subject: string): void {
  const version = count(value, "schema_version");
  if (version !== 1) throw new Error(`${subject} version ${version} is unsupported. This lab supports version 1.`);
}
