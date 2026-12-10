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

// Read display metadata separately from the constraints that determine presence.
function readSchema(value: unknown, root: Schema, seen = new Set<unknown>()): Schema {
	if (!isObject(value) || seen.has(value)) return {};
	seen.add(value);
	if (typeof value.$ref === 'string' && value.$ref.startsWith('#/')) {
		return { ...readSchema(localTarget(value.$ref, root), root, seen), ...value };
	}
	// Nullable parameters commonly wrap their useful metadata in a single branch.
	const variants = value.anyOf ?? value.oneOf;
	if (Array.isArray(variants)) {
		const nonNull = variants.filter((part) => !(isObject(part) && part.type === 'null'));
		if (nonNull.length === 1 && isObject(nonNull[0])) {
			const branch = readSchema(nonNull[0], root, seen);
			const merged = { ...branch, ...value };
			if (variants.length > 1) {
				if (!value.type && typeof branch.type === 'string')
					merged.type = [branch.type, 'null'];
				if (!Object.hasOwn(value, 'enum') && Array.isArray(branch.enum)) {
					merged.enum = [...new Set([...branch.enum, null])];
				}
			}
			return merged;
		}
	}
	return value;
}

function objectFields(schema: unknown, root: Schema) {
	const properties = new Map<string, unknown>();
	const possiblyRequired = new Set<string>();
	const sources = new Set<Schema>();
	const visited = new Map<Schema, Set<string>>();
	let incomplete = false;

	function visit(node: unknown, path: Set<Schema>): Set<string> {
		const required = new Set<string>();
		if (node === true) return required;
		if (!isObject(node) || path.has(node)) {
			incomplete = true;
			return required;
		}
		const cached = visited.get(node);
		if (cached) return cached;
		const next = new Set(path).add(node);
		if (isObject(node.properties)) {
			sources.add(node.properties);
			for (const [name, field] of Object.entries(node.properties)) {
				// Multiple definitions can impose different types, defaults or options.
				if (!properties.has(name)) properties.set(name, field);
				else if (properties.get(name) !== field) properties.set(name, undefined);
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
			for (const name of visit(part, next)) required.add(name);
		}
		for (const variants of [node.anyOf, node.oneOf]) {
			if (!Array.isArray(variants)) continue;
			const branches = variants
				.filter((part) => part !== false)
				.map((part) => visit(part, next));
			for (const name of branches[0] ?? []) {
				if (branches.every((branch) => branch.has(name))) required.add(name);
			}
		}
		const conditionalKeywords = [
			'if',
			'not',
			'dependencies',
			'dependentRequired',
			'dependentSchemas',
			'$dynamicRef',
			'$recursiveRef',
			'minProperties',
		];
		if (conditionalKeywords.some((key) => key in node)) {
			incomplete = true;
		}
		visited.set(node, required);
		return required;
	}

	const required = visit(schema, new Set());
	const names = new Set([...properties.keys(), ...possiblyRequired]);
	return { properties, names, required, possiblyRequired, incomplete, sources };
}

function displayValue(value: unknown) {
	return typeof value === 'string' && value !== '' ? value : JSON.stringify(value);
}

function fieldTypes(field: Schema): string[] {
	if (typeof field.type === 'string') return [field.type];
	if (Array.isArray(field.type)) return field.type.filter((type) => typeof type === 'string');
	const variants = field.anyOf ?? field.oneOf;
	if (Array.isArray(variants)) return [...new Set(variants.filter(isObject).flatMap(fieldTypes))];
	if (field.properties) return ['object'];
	if (field.items) return ['array'];
	return [];
}

function ParameterFields({
	fields,
	root,
	ancestors,
}: {
	fields: ReturnType<typeof objectFields>;
	root: Schema;
	ancestors: Schema[];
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
				const options = Array.isArray(field.enum) ? field.enum : [];
				const nested = objectFields(field.items ?? raw, root);
				const uncertain = incomplete || possiblyRequired.has(name);
				return (
					<div key={name}>
						<dt className="flex flex-wrap items-baseline gap-x-2">
							<code className="font-medium">{name}</code>
							<span className="text-muted-foreground">
								{t(
									required.has(name)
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
							{options.length > 0 && (
								<p>
									{t('panel.mcp.parameters.choices', {
										values: options.map(displayValue).join(', '),
									})}
								</p>
							)}
							{Object.hasOwn(field, 'const') && (
								<p>
									{t('panel.mcp.parameters.choices', {
										values: displayValue(field.const),
									})}
								</p>
							)}
							{Object.hasOwn(field, 'default') && (
								<p>
									{t('panel.mcp.parameters.default', {
										value: displayValue(field.default),
									})}
								</p>
							)}
							{properties.has(name) && raw === undefined && (
								<p>{t('panel.mcp.parameters.seeDefinition')}</p>
							)}
							{nested.names.size > 0 && (
								<div className="mt-1 border-l pl-3">
									<ParameterFields
										fields={nested}
										root={root}
										ancestors={[...ancestors, ...sources]}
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
			<details>
				<summary className="w-fit cursor-pointer text-muted-foreground">
					{t('panel.mcp.parameters.raw')}
				</summary>
				<pre className="mt-1 rounded bg-muted p-2 whitespace-pre-wrap">
					{JSON.stringify(schema, null, 2)}
				</pre>
			</details>
		</details>
	);
}
