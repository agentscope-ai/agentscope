import { Plus, Trash2 } from 'lucide-react';
import { type ReactNode, type Ref, useRef, useState } from 'react';

import type { JSONSchema, JSONSchemaProperty } from '@/api';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import {
	Field,
	FieldContent,
	FieldDescription,
	FieldGroup,
	FieldLabel,
} from '@/components/ui/field.tsx';
import { Input } from '@/components/ui/input';
import { InputGroup, InputGroupAddon, InputGroupInput } from '@/components/ui/input-group';
import {
	Select,
	SelectContent,
	SelectItem,
	SelectTrigger,
	SelectValue,
} from '@/components/ui/select';
import { Textarea } from '@/components/ui/textarea';
import { useTranslation } from '@/i18n/useI18n.ts';
import { isStringArray } from '@/utils/common';

const DEFAULT_SKIP_FIELDS = new Set(['id', 'type']);

export type SchemaFormValue = string | number | boolean | unknown[] | null | undefined;

interface Props {
	schema: JSONSchema;
	values: Record<string, SchemaFormValue>;
	onChange: (key: string, value: SchemaFormValue) => void;
	/** Optional helper text explaining an individual string-array value. */
	arrayItemDescriptionFor?: (key: string, value: string) => string | undefined;
	/** Field names to omit from rendering. Defaults to `id` and `type`. */
	skipFields?: ReadonlySet<string>;
	/** Optional override for a field label. Falls back to `prop.title`. */
	labelFor?: (key: string, prop: JSONSchemaProperty) => string | undefined;
	/** Optional override for a field's placeholder/description. */
	placeholderFor?: (key: string, prop: JSONSchemaProperty) => string | undefined;
	/** Optional override for the helper text shown under a field. */
	descriptionFor?: (key: string, prop: JSONSchemaProperty) => string | undefined;
	/** Prefix for generated DOM IDs (so multiple SchemaForms on one page don't collide). */
	idPrefix?: string;
	/** Layout of non-boolean fields. `horizontal` puts the label left of the control. */
	orientation?: 'vertical' | 'horizontal';
	/** Extra classes for the wrapping FieldGroup. */
	className?: string;
}

function effectiveSchema(prop: JSONSchemaProperty): JSONSchemaProperty {
	if (prop.type) return prop;
	const variant = prop.anyOf?.find((item) => item.type !== 'null');
	return variant ? { ...variant, ...prop } : prop;
}

/** Surface enum values whether they appear at the property root or inside an
 *  `anyOf` variant (Pydantic puts `Literal[...]` directly on the property and
 *  `Literal[...] | None` on the non-null `anyOf` branch). */
function enumValues(prop: JSONSchemaProperty): unknown[] | null {
	if (prop.enum) return prop.enum;
	for (const variant of prop.anyOf ?? []) {
		if (variant.enum) return variant.enum;
	}
	return null;
}

function inferStep(type: string): number | string | undefined {
	if (type === 'integer') return 1;
	if (type === 'number') return 'any';
	return undefined;
}

/** Render control characters as editable, single-line escape sequences. */
function displayStringArrayItem(value: string): string {
	return value
		.replace(/\\/g, '\\\\')
		.replace(/\r/g, '\\r')
		.replace(/\n/g, '\\n')
		.replace(/\t/g, '\\t');
}

/** Restore supported control-character escapes before schema submission. */
function parseStringArrayItem(value: string): string {
	const escapes: Record<string, string> = {
		'\\': '\\',
		r: '\r',
		n: '\n',
		t: '\t',
	};
	return value.replace(/\\([\\rnt])/g, (_, character: string) => escapes[character]);
}

function StringArrayItemInput({
	id,
	value,
	onChange,
	description,
	inputRef,
}: {
	id: string;
	value: string;
	onChange: (value: string) => void;
	description?: string;
	inputRef?: Ref<HTMLInputElement>;
}) {
	const { t } = useTranslation();
	const [draft, setDraft] = useState<string | null>(null);
	return (
		<InputGroup className="min-w-0 flex-1">
			<InputGroupInput
				ref={inputRef}
				id={id}
				className="font-mono"
				value={draft ?? displayStringArrayItem(value)}
				placeholder={description ? undefined : t('schema-form.array.emptyString')}
				aria-describedby={description ? `${id}-description` : undefined}
				onFocus={() => setDraft(displayStringArrayItem(value))}
				onBlur={() => setDraft(null)}
				onChange={(event) => {
					setDraft(event.target.value);
					onChange(parseStringArrayItem(event.target.value));
				}}
			/>
			{description && (
				<InputGroupAddon align="inline-end" className="min-w-0 max-w-[60%] shrink-0">
					<span
						id={`${id}-description`}
						className="truncate text-xs font-normal"
						title={description}
					>
						{description}
					</span>
				</InputGroupAddon>
			)}
		</InputGroup>
	);
}

/** Extract initial values from a JSON Schema's `default` fields. */
export function defaultValuesFromSchema(
	schema: JSONSchema,
	skipFields: ReadonlySet<string> = DEFAULT_SKIP_FIELDS,
): Record<string, SchemaFormValue> {
	const out: Record<string, SchemaFormValue> = {};
	for (const [key, prop] of Object.entries(schema.properties ?? {})) {
		if (skipFields.has(key) || prop.const !== undefined) continue;
		if (prop.default !== undefined) {
			out[key] = prop.default as SchemaFormValue;
		}
	}
	return out;
}

export function SchemaForm({
	schema,
	values,
	onChange,
	arrayItemDescriptionFor,
	skipFields = DEFAULT_SKIP_FIELDS,
	labelFor,
	placeholderFor,
	descriptionFor,
	idPrefix = 'schema-form',
	orientation = 'vertical',
	className,
}: Props) {
	const { t } = useTranslation();
	const pendingArrayInput = useRef<string | null>(null);
	const entries = Object.entries(schema.properties ?? {}).filter(
		([key, prop]) => !skipFields.has(key) && prop.const === undefined,
	);

	return (
		<FieldGroup className={className}>
			{entries.map(([key, prop]) => {
				const fieldId = `${idPrefix}-${key}`;
				const isRequired = schema.required?.includes(key) ?? false;
				const field = effectiveSchema(prop);
				const type = field.type ?? 'string';
				const isBoolean = type === 'boolean';
				const isPassword = prop.format === 'password';
				const isTextarea = prop.format === 'textarea';
				const isNumber = type === 'number' || type === 'integer';
				const enumOpts = enumValues(prop);

				const label = labelFor?.(key, prop) ?? prop.title ?? key.replace(/_/g, ' ');
				const placeholder = placeholderFor?.(key, prop) ?? prop.description;
				const description = descriptionFor?.(key, prop);
				const current = values[key];
				const items = current ?? [];
				const canEditArray =
					type === 'array' && field.items?.type === 'string' && isStringArray(items);

				const labelNode = (
					<FieldLabel htmlFor={fieldId}>
						{label}
						{isRequired && <span className="text-destructive ml-0.5">*</span>}
					</FieldLabel>
				);
				const descriptionNode = description ? (
					<FieldDescription>{description}</FieldDescription>
				) : null;
				/** Label (+ helper text) left of the control when horizontal. */
				const wrap = (control: ReactNode) =>
					orientation === 'horizontal' ? (
						<Field key={key} orientation="horizontal">
							<FieldContent>
								{labelNode}
								{descriptionNode}
							</FieldContent>
							{control}
						</Field>
					) : (
						<Field key={key}>
							{labelNode}
							{control}
							{descriptionNode}
						</Field>
					);

				if (!canEditArray && (type === 'array' || Array.isArray(current))) {
					return wrap(
						<InputGroup>
							<InputGroupInput
								id={fieldId}
								readOnly
								type={isPassword ? 'password' : 'text'}
								value={JSON.stringify(current) ?? ''}
							/>
							<InputGroupAddon align="inline-end" className="text-xs">
								{t('common.readOnly')}
							</InputGroupAddon>
						</InputGroup>,
					);
				}

				if (isBoolean) {
					const boxLabel = (
						<FieldLabel htmlFor={fieldId} className="font-normal">
							{label}
						</FieldLabel>
					);
					return (
						<Field key={key} orientation="horizontal">
							<Checkbox
								id={fieldId}
								checked={!!current}
								onCheckedChange={(checked) => onChange(key, !!checked)}
							/>
							{/* A described checkbox stacks its label and helper
							    text in a column beside the box; without one the
							    label stays inline, so a plain toggle keeps the
							    single centred row it has always had. */}
							{descriptionNode ? (
								<FieldContent>
									{boxLabel}
									{descriptionNode}
								</FieldContent>
							) : (
								boxLabel
							)}
						</Field>
					);
				}

				if (enumOpts) {
					const currentStr =
						current === undefined || current === null ? '' : String(current);
					return wrap(
						<Select value={currentStr} onValueChange={(v) => onChange(key, v)}>
							<SelectTrigger id={fieldId} className="w-full">
								<SelectValue placeholder={placeholder} />
							</SelectTrigger>
							<SelectContent>
								{enumOpts.map((opt) => (
									<SelectItem key={String(opt)} value={String(opt)}>
										{String(opt)}
									</SelectItem>
								))}
							</SelectContent>
						</Select>,
					);
				}

				if (isTextarea) {
					return wrap(
						<Textarea
							id={fieldId}
							rows={3}
							value={(current as string | undefined) ?? ''}
							onChange={(e) => onChange(key, e.target.value)}
							placeholder={placeholder}
						/>,
					);
				}

				if (isNumber) {
					const min = prop.minimum ?? prop.exclusiveMinimum;
					const max = prop.maximum ?? prop.exclusiveMaximum;
					return wrap(
						<Input
							id={fieldId}
							type="number"
							min={min}
							max={max}
							step={inferStep(type)}
							value={current === undefined || current === null ? '' : String(current)}
							onChange={(e) => {
								const raw = e.target.value;
								// Empty input → undefined so JSON.stringify drops the key
								// and the backend applies its own default. Sending "" would
								// fail Pydantic float/int coercion.
								if (raw === '') {
									onChange(key, undefined);
									return;
								}
								const parsed =
									type === 'integer' ? parseInt(raw, 10) : parseFloat(raw);
								onChange(key, Number.isNaN(parsed) ? raw : parsed);
							}}
							placeholder={placeholder}
						/>,
					);
				}

				if (canEditArray) {
					const minimumItems = field.minItems ?? 0;
					const maximumItems = field.maxItems;

					return wrap(
						<div className="space-y-1.5">
							<div className="max-h-44 space-y-1.5 overflow-y-auto pr-1">
								{items.map((item, index) => (
									<div key={index} className="flex items-start gap-1.5">
										<StringArrayItemInput
											id={index === 0 ? fieldId : `${fieldId}-${index}`}
											inputRef={(input) => {
												if (
													input &&
													pendingArrayInput.current === input.id
												) {
													pendingArrayInput.current = null;
													input.focus({ preventScroll: true });
													input.scrollIntoView({
														block: 'nearest',
														inline: 'nearest',
													});
												}
											}}
											value={item}
											description={arrayItemDescriptionFor?.(key, item)}
											onChange={(value) => {
												const next = [...items];
												next[index] = value;
												onChange(key, next);
											}}
										/>
										<Button
											type="button"
											variant="ghost"
											size="icon-sm"
											className="text-muted-foreground hover:text-destructive"
											disabled={items.length <= minimumItems}
											aria-label={t('schema-form.array.remove', {
												index: index + 1,
											})}
											tooltip={t('schema-form.array.remove', {
												index: index + 1,
											})}
											onClick={() => {
												onChange(
													key,
													items.filter(
														(_, itemIndex) => itemIndex !== index,
													),
												);
											}}
										>
											<Trash2 />
										</Button>
									</div>
								))}
							</div>
							<Button
								type="button"
								variant="outline"
								size="sm"
								className="w-full border-dashed text-muted-foreground"
								disabled={
									maximumItems !== undefined && items.length >= maximumItems
								}
								onClick={() => {
									pendingArrayInput.current =
										items.length === 0 ? fieldId : `${fieldId}-${items.length}`;
									onChange(key, [...items, '']);
								}}
							>
								<Plus />
								{t('schema-form.array.add')}
							</Button>
						</div>,
					);
				}

				return wrap(
					<Input
						id={fieldId}
						type={isPassword ? 'password' : 'text'}
						value={(current as string | undefined) ?? ''}
						onChange={(e) => onChange(key, e.target.value)}
						placeholder={placeholder}
					/>,
				);
			})}
		</FieldGroup>
	);
}
