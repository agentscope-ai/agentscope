import { useTranslation } from '@/i18n/useI18n';

type Schema = Record<string, unknown>;

function isObject(value: unknown): value is Schema {
	return value !== null && typeof value === 'object' && !Array.isArray(value);
}

// Resolve local references only. Keep the original definition for the disclosure.
function readSchema(value: unknown, root: Schema, seen = new Set<unknown>()): Schema {
	if (!isObject(value) || seen.has(value)) return {};
	seen.add(value);
	if (typeof value.$ref === 'string' && value.$ref.startsWith('#/')) {
		let target: unknown = root;
		for (const token of value.$ref.slice(2).split('/')) {
			const key = token.replace(/~1/g, '/').replace(/~0/g, '~');
			target = isObject(target) && Object.hasOwn(target, key) ? target[key] : undefined;
		}
		return { ...readSchema(target, root, seen), ...value };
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
	schema,
	root,
	ancestors,
}: {
	schema: Schema;
	root: Schema;
	ancestors: unknown[];
}) {
	const { t } = useTranslation();
	const properties = isObject(schema.properties) ? schema.properties : {};
	const required = Array.isArray(schema.required)
		? schema.required.filter((value) => typeof value === 'string')
		: [];
	const names = new Set([...Object.keys(properties), ...required]);
	if (!names.size || ancestors.includes(properties)) return null;

	return (
		<dl className="space-y-2">
			{Array.from(names, (name) => {
				const field = readSchema(properties[name], root);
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
				const nested = field.items ? readSchema(field.items, root) : field;
				return (
					<div key={name}>
						<dt className="flex flex-wrap items-baseline gap-x-2">
							<code className="font-medium">{name}</code>
							<span className="text-muted-foreground">
								{t(
									required.includes(name)
										? 'panel.mcp.parameters.required'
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
							{isObject(nested.properties) && (
								<div className="mt-1 border-l pl-3">
									<ParameterFields
										schema={nested}
										root={root}
										ancestors={[...ancestors, properties]}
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
	const root = readSchema(schema, schema);
	const hasFields =
		(isObject(root.properties) && Object.keys(root.properties).length > 0) ||
		(Array.isArray(root.required) && root.required.length > 0);
	const noInputs =
		(isObject(root.properties) || root.additionalProperties === false) &&
		!root.additionalProperties &&
		Object.keys(root).every((key) =>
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
			{hasFields ? (
				<ParameterFields schema={root} root={schema} ancestors={[]} />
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
