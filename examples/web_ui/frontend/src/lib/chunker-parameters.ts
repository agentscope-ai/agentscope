import type { JSONSchema } from '@/api';
import type { SchemaFormValue } from '@/components/form/SchemaForm';

type InputPath = (string | number)[];
type Parameters = Record<string, unknown>;

function child(parent: unknown, key: string | number): unknown {
	if (typeof key === 'number') return Array.isArray(parent) ? parent.at(key) : undefined;
	if (parent && typeof parent === 'object' && Object.hasOwn(parent, key)) {
		return (parent as Parameters)[key];
	}
	return undefined;
}

function inputField(schema: JSONSchema, saved: Parameters, field: string) {
	const paths = schema.properties?.[field]?.['x-input-paths'] ?? [[field]];
	for (const path of paths) {
		const value = path.reduce<unknown>(child, saved);
		if (value !== undefined) return { path, value };
	}
	return { path: paths[0], value: undefined };
}

export function chunkerFormValues(
	schema: JSONSchema | undefined,
	saved: Parameters,
): Record<string, SchemaFormValue> {
	if (!schema) return {};
	return Object.fromEntries(
		Object.keys(schema.properties ?? {}).flatMap((field) => {
			const { value } = inputField(schema, saved, field);
			return value === undefined ? [] : [[field, value as SchemaFormValue]];
		}),
	);
}

// Copy the edited branch so sibling fields and the original view survive.
function writePath(parent: unknown, path: InputPath, value: unknown): unknown {
	if (!path.length) return value;
	const [key, ...rest] = path;
	const next = writePath(child(parent, key), rest, value);
	if (typeof key === 'number') {
		const items: unknown[] = Array.isArray(parent) ? [...parent] : [];
		if (key < 0 && items.length < -key) items.length = -key;
		items[key < 0 ? items.length + key : key] = next;
		while (items.length && items.at(-1) === undefined) items.pop();
		return items.length ? items : undefined;
	}
	const object = { ...(parent as Parameters), [key]: next };
	if (next === undefined) delete object[key];
	return Object.keys(object).length ? object : undefined;
}

export function chunkerRequestParameters(
	schema: JSONSchema | null,
	saved: Parameters,
	values: Record<string, SchemaFormValue>,
): Parameters {
	if (!schema) return saved;
	let result = saved;
	for (const [field, value] of Object.entries(values)) {
		const input = inputField(schema, saved, field);
		if (value !== input.value) {
			result = (writePath(result, input.path, value) as Parameters | undefined) ?? {};
		}
	}
	return result;
}
