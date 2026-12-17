import { LazyDetails } from '@/components/ui/lazy-details';
import { useTranslation } from '@/i18n/useI18n';

type Schema = Record<string, unknown>;

function isObject(value: unknown): value is Schema {
	return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function localTarget(ref: unknown, root: Schema): unknown {
	if (ref === '#') return root;
	if (typeof ref !== 'string' || !ref.startsWith('#/')) return undefined;
	let target: unknown = root;
	for (const token of ref.slice(2).split('/')) {
		const key = token.replace(/~1/g, '/').replace(/~0/g, '~');
		target = isObject(target) && Object.hasOwn(target, key) ? target[key] : undefined;
	}
	return target;
}

const annotations = ['title', 'description', 'default', 'examples', '$comment'];
const choiceKeywords = new Set(['type', 'enum', 'const', ...annotations]);

function isNullBranch(part: unknown) {
	return isObject(part) && part.type === 'null' && Object.keys(part).length === 1;
}

function acceptsChoice(schema: Schema, value: unknown) {
	const types = Array.isArray(schema.type) ? schema.type : [schema.type];
	const type = Array.isArray(value) ? 'array' : value === null ? 'null' : typeof value;
	return (
		(!schema.type ||
			types.includes(type) ||
			(types.includes('integer') && Number.isInteger(value))) &&
		(!Object.hasOwn(schema, 'const') || schema.const === value) &&
		(!Array.isArray(schema.enum) || schema.enum.includes(value))
	);
}

function listedChoices(schema: Schema): unknown[] | undefined {
	if (Array.isArray(schema.enum)) return schema.enum;
	if (Object.hasOwn(schema, 'const')) return [schema.const];
	if (schema.type === 'null') return [null];
}

// Infer choices only for finite scalar branches whose assertions we can evaluate.
function unionChoices(schema: Schema, keyword: 'anyOf' | 'oneOf', branches: unknown[]) {
	if (Object.keys(schema).some((key) => key !== keyword && !choiceKeywords.has(key))) return;
	const matches = new Map<unknown, number>();
	for (const branch of branches) {
		if (branch === false) continue;
		if (!isObject(branch) || Object.keys(branch).some((key) => !choiceKeywords.has(key)))
			return;
		const values = listedChoices(branch);
		if (!values) return;
		for (const value of new Set(values)) {
			if (value !== null && typeof value === 'object') return;
			if (acceptsChoice(branch, value)) matches.set(value, (matches.get(value) ?? 0) + 1);
		}
	}
	return [...matches.keys()].filter(
		(value) =>
			(keyword === 'anyOf' || matches.get(value) === 1) && acceptsChoice(schema, value),
	);
}

// References and their siblings all constrain the same value. Keep the
// individual assertions intact until each candidate has been checked.
function fieldChoices(raw: unknown, root: Schema): unknown[] | undefined {
	const constraints: Schema[] = [];
	const seen = new Set<unknown>();
	let node = raw;
	while (node !== true) {
		if (!isObject(node) || seen.has(node)) return;
		seen.add(node);
		const { $ref, ...local } = node;
		const keyword = Array.isArray(local.anyOf) ? 'anyOf' : 'oneOf';
		const variants = local[keyword];
		if (Array.isArray(variants)) {
			const choices = unionChoices(local, keyword, variants);
			if (!choices) return;
			constraints.push({ enum: choices });
		} else {
			if (Object.keys(local).some((key) => !choiceKeywords.has(key))) return;
			constraints.push(local);
		}
		if ($ref === undefined) break;
		node = localTarget($ref, root);
	}
	const candidates = constraints.map(listedChoices).find((choices) => choices !== undefined);
	if (!candidates) return;
	// Object and array equality across independent constraints needs structural comparison.
	if (constraints.length > 1 && candidates.some((v) => v !== null && typeof v === 'object'))
		return;
	return candidates.filter((v) =>
		constraints.every((constraint) => acceptsChoice(constraint, v)),
	);
}

// Read display metadata separately from choice and presence constraints.
function readSchema(value: unknown, root: Schema, seen = new Set<unknown>()): Schema {
	if (!isObject(value) || seen.has(value)) return {};
	seen.add(value);
	if (typeof value.$ref === 'string' && value.$ref.startsWith('#/')) {
		return { ...readSchema(localTarget(value.$ref, root), root, seen), ...value };
	}
	// Nullable parameters commonly wrap their useful metadata in a single branch.
	const keyword = Array.isArray(value.anyOf) ? 'anyOf' : 'oneOf';
	const variants = value[keyword];
	if (Array.isArray(variants)) {
		const merged =
			variants.length === 1
				? { ...readSchema(variants[0], root, seen), ...value }
				: { ...value };
		const nonNull = variants.filter((part) => !isNullBranch(part));
		if (variants.length > 1 && nonNull.length === 1 && isObject(nonNull[0])) {
			const branch = readSchema(nonNull[0], root, seen);
			if (!value.type && typeof branch.type === 'string') {
				const acceptsNull = keyword === 'anyOf' || variants.length === 2;
				merged.type = acceptsNull ? [branch.type, 'null'] : branch.type;
			}
			// Only the array branch can constrain an element. Keep its item schema
			// at the element level, including local references and required fields.
			if (branch.type === 'array' && !Object.hasOwn(value, 'items'))
				merged.items = branch.items;
		}
		return merged;
	}
	return value;
}

type ObjectConstraints = { properties: Map<string, unknown>; required: Set<string> };

const directBranchKeywords = new Set(['properties', 'required', ...annotations]);
const arrayMetadata = new Set([...annotations, '$defs', 'definitions', '$schema']);

// Unhandled object assertions can narrow even explicitly declared properties.
const knownObjectKeywords = new Set([
	...directBranchKeywords,
	'type',
	'additionalProperties',
	'allOf',
	'anyOf',
	'oneOf',
	'if',
	'then',
	'else',
	'dependentSchemas',
	'not',
	'$ref',
	'$defs',
	'definitions',
	'$schema',
	'deprecated',
	'readOnly',
	'writeOnly',
]);

function sameDefinition(left: unknown, right: unknown): boolean {
	if (left === right) return true;
	if (Array.isArray(left)) {
		return (
			Array.isArray(right) &&
			left.length === right.length &&
			left.every((value, index) => sameDefinition(value, right[index]))
		);
	}
	if (!isObject(left) || !isObject(right)) return false;
	const keys = Object.keys(left);
	return (
		keys.length === Object.keys(right).length &&
		keys.every((key) => Object.hasOwn(right, key) && sameDefinition(left[key], right[key]))
	);
}

// Disjoint values of a required property distinguish the object branches.
function haveDisjointTags(branches: ObjectConstraints[], root: Schema) {
	for (const name of branches[0]?.required ?? []) {
		const seen = new Set<unknown>();
		const disjoint = branches.every((branch) => {
			if (!branch.required.has(name)) return false;
			const values = fieldChoices(branch.properties.get(name), root);
			if (
				!values?.length ||
				values.some((v) => (v !== null && typeof v === 'object') || seen.has(v))
			)
				return false;
			for (const value of values) seen.add(value);
			return true;
		});
		if (disjoint) return true;
	}
	return false;
}

// Project array constraints onto a single element. An unresolved reference or a
// positional constraint cannot be summarized as one schema for every element.
function arrayItemSchema(raw: unknown, root: Schema): unknown {
	const items: unknown[] = [];
	function collect(node: unknown, path: Set<Schema>): boolean {
		if (node === true) return true;
		if (!isObject(node) || path.has(node)) return false;
		const next = new Set(path).add(node);
		for (const [key, value] of Object.entries(node)) {
			if (key === 'items') {
				if (value !== true) items.push(value);
			} else if (key === '$ref') {
				if (!collect(localTarget(value, root), next)) return false;
			} else if (key === 'anyOf' || key === 'oneOf') {
				if (!Array.isArray(value)) return false;
				const branches = value.filter((part) => !isNullBranch(part));
				if (branches.length !== 1 || !collect(branches[0], next)) return false;
			} else if (key === 'allOf' && Array.isArray(value)) {
				if (!value.every((part) => collect(part, next))) return false;
			} else if (key === 'type') {
				if (value !== 'array' && !(Array.isArray(value) && value.includes('array')))
					return false;
			} else if (key === 'maxItems') {
				if (typeof value !== 'number' || !Number.isInteger(value) || value <= 0)
					return false;
			} else if (key !== 'minItems' && !arrayMetadata.has(key)) {
				return false;
			}
		}
		return true;
	}
	if (!collect(raw, new Set())) return undefined;
	if (items.includes(false)) return false;
	if (!items.length) return true;
	return items.length === 1 ? items[0] : { allOf: items };
}

function objectFields(schema: unknown, root: Schema) {
	const possiblyRequired = new Set<string>();
	const detailsInDefinition = new Set<string>();
	const sources = new Set<Schema>();
	const visited = new Map<Schema, ObjectConstraints>();
	const additionalPropertyScopes: Schema[] = [];
	let incomplete = false;

	// Return whether the branch can restrict the object that activates it.
	function markConditionalFields(branch: unknown, negated = false) {
		if (branch === undefined || (negated ? branch === false : branch === true)) return false;
		if (
			!isObject(branch) ||
			Object.keys(branch).some(
				(key) =>
					!directBranchKeywords.has(key) && !(key === 'type' && branch.type === 'object'),
			)
		) {
			incomplete = true;
			return true;
		}
		const properties = isObject(branch.properties) ? branch.properties : {};
		const names = Object.keys(properties).filter((name) => {
			const field = properties[name];
			return (
				field !== true &&
				!(isObject(field) && Object.keys(field).every((key) => annotations.includes(key)))
			);
		});
		const required = Array.isArray(branch.required) ? branch.required : [];
		// Negating an unconditional object schema can exclude the entire object.
		if (negated && !names.length && !required.length) incomplete = true;
		for (const name of names) {
			detailsInDefinition.add(name);
			if (negated) possiblyRequired.add(name);
		}
		for (const name of required) {
			if (typeof name !== 'string') continue;
			possiblyRequired.add(name);
			// Under "not", requiring a field can forbid supplying it with any value.
			if (negated) detailsInDefinition.add(name);
		}
		return negated || names.length > 0 || required.length > 0;
	}

	function visit(node: unknown, path: Set<Schema>): ObjectConstraints {
		const properties = new Map<string, unknown>();
		const required = new Set<string>();
		const constraints = { properties, required };
		if (node === true) return constraints;
		if (!isObject(node) || path.has(node)) {
			incomplete = true;
			return constraints;
		}
		const cached = visited.get(node);
		if (cached) return cached;
		const next = new Set(path).add(node);
		if (Object.keys(node).some((key) => !knownObjectKeywords.has(key))) incomplete = true;
		if ('additionalProperties' in node && node.additionalProperties !== true) {
			additionalPropertyScopes.push(isObject(node.properties) ? node.properties : {});
		}
		if (isObject(node.properties)) {
			sources.add(node.properties);
			for (const [name, field] of Object.entries(node.properties)) {
				properties.set(name, field);
			}
		}
		for (const name of Array.isArray(node.required) ? node.required : []) {
			if (typeof name === 'string') {
				required.add(name);
				possiblyRequired.add(name);
			}
		}
		const conjuncts = Array.isArray(node.allOf) ? [...node.allOf] : [];
		if ('$ref' in node) conjuncts.push(localTarget(node.$ref, root));
		for (const part of conjuncts) {
			const conjunct = visit(part, next);
			for (const name of conjunct.required) required.add(name);
			for (const [name, field] of conjunct.properties) {
				if (!properties.has(name)) properties.set(name, field);
				else if (!sameDefinition(properties.get(name), field)) {
					const previous = properties.get(name);
					if (previous === false || field === false) {
						properties.set(name, false);
						continue;
					}
					const left = fieldChoices(previous, root);
					const right = fieldChoices(field, root);
					if (
						left &&
						right &&
						[...left, ...right].every((v) => v === null || typeof v !== 'object')
					) {
						const shared = left.filter((value) => right.includes(value));
						properties.set(name, shared.length ? { enum: shared } : false);
						continue;
					}
					properties.set(name, undefined);
					detailsInDefinition.add(name);
				}
			}
		}
		for (const variants of [node.anyOf, node.oneOf]) {
			if (!Array.isArray(variants)) continue;
			// A null branch cannot constrain object fields, even with annotations.
			const branches = variants
				.filter((part) => part !== false && !(isObject(part) && part.type === 'null'))
				.map((part) => visit(part, next));
			if (
				variants === node.oneOf &&
				branches.length !== 1 &&
				!haveDisjointTags(branches, root)
			) {
				// Matching more than one alternative can invalidate the whole object.
				incomplete = true;
			}
			for (const name of branches[0]?.required ?? []) {
				if (branches.every((branch) => branch.required.has(name))) required.add(name);
			}
			// An alternative that omits a property imposes no value constraint on it.
			const names = new Set(branches.flatMap((branch) => [...branch.properties.keys()]));
			for (const name of names) {
				const first = branches[0].properties.get(name);
				const shared =
					first !== undefined &&
					branches.every((branch) => sameDefinition(first, branch.properties.get(name)));
				if (
					!shared ||
					(properties.has(name) && !sameDefinition(properties.get(name), first))
				) {
					detailsInDefinition.add(name);
				}
				if (!properties.has(name)) properties.set(name, shared ? first : undefined);
			}
		}
		if (typeof node.if === 'boolean') {
			markConditionalFields(node.if ? node.then : node.else);
		} else if ('if' in node) {
			if ([node.then, node.else].some((branch) => branch !== undefined && branch !== true)) {
				// A branch may be impossible, ruling out the values that select it.
				markConditionalFields(node.if, true);
			}
			markConditionalFields(node.then);
			markConditionalFields(node.else);
		}
		if (isObject(node.dependentSchemas)) {
			for (const [trigger, branch] of Object.entries(node.dependentSchemas)) {
				if (branch === false || markConditionalFields(branch)) {
					detailsInDefinition.add(trigger);
					possiblyRequired.add(trigger);
				}
			}
		}
		markConditionalFields(node.not, true);
		visited.set(node, constraints);
		return constraints;
	}

	const { properties, required } = visit(schema, new Set());
	const names = new Set([...properties.keys(), ...possiblyRequired]);
	for (const name of names) {
		if (additionalPropertyScopes.some((properties) => !Object.hasOwn(properties, name))) {
			detailsInDefinition.add(name);
		}
	}
	return {
		properties,
		names,
		required,
		possiblyRequired,
		detailsInDefinition,
		incomplete,
		sources,
	};
}

function displayValue(value: unknown) {
	return typeof value === 'string' && value !== '' ? value : JSON.stringify(value);
}

function fieldTypes(field: Schema): string[] {
	if (typeof field.type === 'string') return [field.type];
	if (Array.isArray(field.type)) return field.type.filter((type) => typeof type === 'string');
	const variants = field.anyOf ?? field.oneOf;
	if (Array.isArray(variants)) {
		const branches = variants
			.filter((part) => part !== false)
			.map((part) => (isObject(part) ? fieldTypes(part) : []));
		return branches.every((types) => types.length > 0) ? [...new Set(branches.flat())] : [];
	}
	if (field.properties) return ['object'];
	if (field.items) return ['array'];
	return [];
}

function ParameterFields({
	fields,
	root,
	ancestors,
	parentNeedsDefinition = false,
}: {
	fields: ReturnType<typeof objectFields>;
	root: Schema;
	ancestors: Schema[];
	parentNeedsDefinition?: boolean;
}) {
	const { t } = useTranslation();
	const { properties, names, required, possiblyRequired, incomplete, sources } = fields;
	if (!names.size || ancestors.some((source) => sources.has(source))) return null;

	return (
		<dl className="space-y-2">
			{Array.from(names, (name) => {
				const raw = properties.get(name);
				const field = readSchema(raw, root);
				const typeLabel = fieldTypes(field)
					.map((type) =>
						t(`panel.mcp.parameters.types.${type}`, {
							defaultValue: '',
						}),
					)
					.filter(Boolean)
					.join(' / ');
				const description =
					typeof field.description === 'string' && field.description.trim();
				const items = field.items === undefined ? undefined : arrayItemSchema(raw, root);
				const needsDefinition =
					parentNeedsDefinition ||
					incomplete ||
					fields.detailsInDefinition.has(name) ||
					(field.items !== undefined && items === undefined);
				const options = needsDefinition ? undefined : fieldChoices(raw, root);
				const showDefault =
					Object.hasOwn(field, 'default') &&
					(options === undefined ||
						options.some((value) => sameDefinition(value, field.default)));
				const nested = objectFields(field.items === undefined ? raw : items, root);
				const uncertain = parentNeedsDefinition || incomplete || possiblyRequired.has(name);
				return (
					<div key={name}>
						<dt className="flex flex-wrap items-baseline gap-x-2">
							<code className="font-medium">{name}</code>
							<span className="text-muted-foreground">
								{t(
									raw === false
										? 'panel.mcp.parameters.prohibited'
										: required.has(name)
											? 'panel.mcp.parameters.required'
											: uncertain
												? 'panel.mcp.parameters.seeDefinition'
												: 'panel.mcp.parameters.optional',
								)}
							</span>
						</dt>
						<dd className="space-y-0.5">
							{(description || typeLabel) && (
								<p className="whitespace-pre-wrap">{description || typeLabel}</p>
							)}
							{options && options.length > 0 && (
								<p>
									{t('panel.mcp.parameters.choices', {
										values: options.map(displayValue).join(', '),
									})}
								</p>
							)}
							{showDefault && (
								<p>
									{t('panel.mcp.parameters.default', {
										value: displayValue(field.default),
									})}
								</p>
							)}
							{(needsDefinition ||
								(!options?.length &&
									(Object.hasOwn(field, '$ref') ||
										Array.isArray(field.enum) ||
										Object.hasOwn(field, 'const'))) ||
								Array.isArray(field.anyOf) ||
								Array.isArray(field.oneOf)) &&
								(required.has(name) || !uncertain) && (
									<p>{t('panel.mcp.parameters.seeDefinition')}</p>
								)}
							{nested.names.size > 0 && (
								<div className="mt-1 border-l pl-3">
									<ParameterFields
										fields={nested}
										root={root}
										ancestors={[...ancestors, ...sources]}
										parentNeedsDefinition={needsDefinition}
									/>
								</div>
							)}
						</dd>
					</div>
				);
			})}
		</dl>
	);
}

export function McpToolParameters({ schema }: { schema: Schema }) {
	const { t } = useTranslation();
	const fields = objectFields(schema, schema);
	const noInputs =
		(isObject(schema.properties) || schema.additionalProperties === false) &&
		!schema.additionalProperties &&
		Object.keys(schema).every((key) =>
			[
				'type',
				'properties',
				'required',
				'additionalProperties',
				'title',
				'description',
				'$schema',
				'$defs',
				'definitions',
			].includes(key),
		);

	return (
		<details className="space-y-2 border-t pt-2">
			<summary className="cursor-pointer font-medium">
				{t('panel.mcp.parameters.title')}
			</summary>
			{fields.names.size ? (
				<ParameterFields fields={fields} root={schema} ancestors={[]} />
			) : (
				<p>
					{t(
						noInputs
							? 'panel.mcp.parameters.none'
							: 'panel.mcp.parameters.seeDefinition',
					)}
				</p>
			)}
			<LazyDetails
				summaryClassName="w-fit cursor-pointer text-muted-foreground"
				summary={t('panel.mcp.parameters.raw')}
			>
				{() => (
					<pre className="mt-1 rounded bg-muted p-2 whitespace-pre-wrap">
						{JSON.stringify(schema, null, 2)}
					</pre>
				)}
			</LazyDetails>
		</details>
	);
}
