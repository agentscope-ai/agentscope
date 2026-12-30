import { CheckCircle, CircleAlert, Loader2, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';

import type { ChunkerInfo, JSONSchema, KnowledgeBaseView, UpdateKnowledgeBaseRequest } from '@/api';
import {
	type SchemaFormValue,
	SchemaForm,
	defaultValuesFromSchema,
} from '@/components/form/SchemaForm';
import { ChunkerConfigSummary } from '@/components/knowledge/ChunkerConfigSummary';
import { ChunkerSelect } from '@/components/select/ChunkerSelect';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert.tsx';
import { Badge } from '@/components/ui/badge.tsx';
import { Button } from '@/components/ui/button.tsx';
import {
	Dialog,
	DialogContent,
	DialogDescription,
	DialogFooter,
	DialogHeader,
	DialogTitle,
} from '@/components/ui/dialog.tsx';
import { Field, FieldGroup, FieldLabel } from '@/components/ui/field.tsx';
import { Input } from '@/components/ui/input.tsx';
import { Separator } from '@/components/ui/separator.tsx';
import { Textarea } from '@/components/ui/textarea.tsx';
import { useChunkers } from '@/hooks/useChunkers';
import { useTranslation } from '@/i18n/useI18n.ts';
import { formatApiErrorForAlert } from '@/lib/api-error.ts';
import { chunkerFormValues, chunkerRequestParameters } from '@/lib/chunker-parameters';
import { formatChunkerSeparator } from '@/utils/chunker';
import { isStringArray } from '@/utils/common';

interface Props {
	open: boolean;
	onOpenChange: (open: boolean) => void;
	knowledgeBase: KnowledgeBaseView | null;
	update: (id: string, body: UpdateKnowledgeBaseRequest) => Promise<KnowledgeBaseView>;
}

const NO_SKIP = new Set<string>();
const HORIZONTAL_FIELD_WIDTH = '[&>[data-orientation=horizontal]>:last-child]:w-48';

function canonicalize(value: unknown): unknown {
	if (Array.isArray(value)) return value.map(canonicalize);
	if (value !== null && typeof value === 'object') {
		return Object.fromEntries(
			Object.entries(value as Record<string, unknown>)
				.sort(([left], [right]) => left.localeCompare(right))
				.map(([key, nestedValue]) => [key, canonicalize(nestedValue)]),
		);
	}
	return value;
}

function stableParameters(parameters: Record<string, unknown>): string {
	return JSON.stringify(canonicalize(parameters));
}

/**
 * Dialog to edit knowledge-base metadata and chunking. The embedding
 * model remains read-only because its dimension sizes the collection.
 */
export function EditKnowledgeBaseDialog({ open, onOpenChange, knowledgeBase, update }: Props) {
	const { t } = useTranslation();
	const { chunkers, updatesEnabled, loading: chunkersLoading } = useChunkers();
	const canEditChunker = updatesEnabled && chunkers.length > 0;
	const [name, setName] = useState('');
	const [description, setDescription] = useState('');
	const [selectedChunkerType, setSelectedChunkerType] = useState('');
	const [chunkerParams, setChunkerParams] = useState<Record<string, SchemaFormValue>>({});
	const [submitting, setSubmitting] = useState(false);
	const [errorKey, setErrorKey] = useState<string | null>(null);
	const [errorMessage, setErrorMessage] = useState<string | null>(null);

	const currentConfig = knowledgeBase?.chunker_config;
	const currentType = currentConfig?.type ?? (chunkers.length ? 'approx_token' : '');
	const currentSchema = chunkers.find(
		(chunker) => chunker.type === currentType,
	)?.parameter_schema;
	const currentDefaults = useMemo(
		() => (currentSchema ? defaultValuesFromSchema(currentSchema, NO_SKIP) : {}),
		[currentSchema],
	);
	const editableParameters = knowledgeBase?.editable_chunker_parameters;
	const savedParameters = useMemo(() => {
		if (editableParameters != null) {
			return editableParameters;
		}
		const saved = Object.entries(currentConfig?.parameters ?? {}).filter(
			([key]) =>
				!currentSchema ||
				currentSchema.additionalProperties ||
				Object.hasOwn(currentSchema.properties ?? {}, key),
		);
		return Object.fromEntries(saved);
	}, [currentConfig, currentSchema, editableParameters]);
	const initialParameters = useMemo(
		() => chunkerFormValues(currentSchema, savedParameters),
		[currentSchema, savedParameters],
	);

	const selectedChunker = useMemo<ChunkerInfo | null>(
		() => chunkers.find((chunker) => chunker.type === selectedChunkerType) ?? null,
		[chunkers, selectedChunkerType],
	);

	const chunkerParamSchema = useMemo<JSONSchema | null>(
		() => selectedChunker?.parameter_schema ?? null,
		[selectedChunker],
	);

	const handleSelectChunker = useCallback(
		(type: string) => {
			setSelectedChunkerType(type);
			if (type === currentType) {
				setChunkerParams(initialParameters);
				return;
			}
			const schema = chunkers.find((chunker) => chunker.type === type)?.parameter_schema;
			setChunkerParams(schema ? defaultValuesFromSchema(schema, NO_SKIP) : {});
		},
		[chunkers, currentType, initialParameters],
	);

	const handleChunkerParamChange = useCallback((key: string, value: SchemaFormValue) => {
		setChunkerParams((previous) => ({ ...previous, [key]: value }));
	}, []);

	useEffect(() => {
		if (!open || !knowledgeBase) return;
		setName(knowledgeBase.name);
		setDescription(knowledgeBase.description ?? '');
		setErrorKey(null);
		setErrorMessage(null);
		setSubmitting(false);
	}, [open, knowledgeBase]);

	useEffect(() => {
		if (!open || !knowledgeBase || chunkersLoading) return;
		setSelectedChunkerType(currentType);
		setChunkerParams(initialParameters);
	}, [open, knowledgeBase, chunkersLoading, currentType, initialParameters]);

	const submittedParameters = useMemo(() => {
		const params = { ...chunkerParams };
		if (selectedChunkerType === 'recursive_token' && isStringArray(params.separators)) {
			// Only the final empty separator denotes the character fallback.
			params.separators = params.separators.filter(
				(value, index, items) => value !== '' || index === items.length - 1,
			);
		}
		return params;
	}, [chunkerParams, selectedChunkerType]);

	const chunkerChanged = useMemo(() => {
		if (!canEditChunker || !knowledgeBase || !selectedChunkerType) return false;
		const defined = Object.fromEntries(
			Object.entries(submittedParameters).filter(([, value]) => value !== undefined),
		);
		return (
			currentType !== selectedChunkerType ||
			stableParameters({ ...currentDefaults, ...initialParameters }) !==
				stableParameters({ ...currentDefaults, ...defined })
		);
	}, [
		canEditChunker,
		knowledgeBase,
		currentType,
		selectedChunkerType,
		initialParameters,
		currentDefaults,
		submittedParameters,
	]);

	const handleSubmit = async () => {
		if (!knowledgeBase) return;
		const trimmedName = name.trim();
		if (!trimmedName) {
			setErrorKey('dialog-knowledge-base-edit.errors.nameRequired');
			return;
		}
		if (canEditChunker && !selectedChunkerType) {
			setErrorKey('dialog-knowledge-base-edit.errors.chunkerRequired');
			return;
		}
		setErrorKey(null);
		setErrorMessage(null);
		setSubmitting(true);
		try {
			const chunkerConfig = chunkerChanged
				? {
						type: selectedChunkerType,
						parameters: chunkerRequestParameters(
							chunkerParamSchema,
							selectedChunkerType === currentType ? savedParameters : {},
							submittedParameters,
						),
					}
				: undefined;
			const view = await update(knowledgeBase.id, {
				name: trimmedName,
				description: description.trim(),
				...(chunkerConfig && { chunker_config: chunkerConfig }),
			});
			// Built-in chunkers persist defaults even for omitted fields.
			const defaults = chunkerParamSchema
				? defaultValuesFromSchema(chunkerParamSchema, NO_SKIP)
				: {};
			if (
				chunkerConfig &&
				(view.chunker_config?.type !== chunkerConfig.type ||
					stableParameters({ ...defaults, ...view.chunker_config.parameters }) !==
						stableParameters({ ...defaults, ...chunkerConfig.parameters }))
			) {
				setErrorKey('dialog-knowledge-base-edit.errors.chunkerNotSaved');
				return;
			}
			onOpenChange(false);
		} catch (error) {
			setErrorMessage(formatApiErrorForAlert(error));
		} finally {
			setSubmitting(false);
		}
	};

	const embeddingModelLabel = knowledgeBase
		? `${knowledgeBase.embedding_model_config.model} · ${knowledgeBase.embedding_model_config.dimensions}d`
		: '';

	return (
		<Dialog open={open} onOpenChange={onOpenChange}>
			<DialogContent className="!w-[560px] !max-w-[calc(100vw-2rem)] max-h-[calc(100vh-2rem)] overflow-y-auto">
				<DialogHeader>
					<DialogTitle>{t('dialog-knowledge-base-edit.title')}</DialogTitle>
					<DialogDescription>
						{t('dialog-knowledge-base-edit.description')}
					</DialogDescription>
				</DialogHeader>
				{chunkerChanged && (
					<Alert>
						<RefreshCw className="size-4" />
						<AlertTitle>{t('dialog-knowledge-base-edit.reindex.title')}</AlertTitle>
						<AlertDescription>
							{t('dialog-knowledge-base-edit.reindex.description')}
						</AlertDescription>
					</Alert>
				)}
				<FieldGroup className={HORIZONTAL_FIELD_WIDTH}>
					<Field>
						<FieldLabel>{t('dialog-knowledge-base-edit.name.label')}</FieldLabel>
						<Input
							value={name}
							onChange={(e) => setName(e.target.value)}
							placeholder={t('dialog-knowledge-base-edit.name.placeholder')}
							disabled={submitting}
						/>
					</Field>
					<Field>
						<FieldLabel>
							{t('dialog-knowledge-base-edit.descriptionField.label')}
						</FieldLabel>
						<Textarea
							value={description}
							onChange={(e) => setDescription(e.target.value)}
							placeholder={t(
								'dialog-knowledge-base-edit.descriptionField.placeholder',
							)}
							disabled={submitting}
							rows={3}
						/>
					</Field>
					<Separator />
					<Field orientation="horizontal">
						<FieldLabel>
							{t('dialog-knowledge-base-edit.embeddingModel.label')}
						</FieldLabel>
						<Badge variant="secondary" className="font-mono">
							{embeddingModelLabel}
						</Badge>
					</Field>
					{canEditChunker && (
						<>
							<Field orientation="horizontal">
								<FieldLabel>
									{t('dialog-knowledge-base-edit.chunker.label')}
								</FieldLabel>
								<ChunkerSelect
									value={selectedChunkerType}
									chunkers={chunkers}
									loading={chunkersLoading}
									onChange={handleSelectChunker}
									disabled={submitting}
								/>
							</Field>
							{chunkerParamSchema && (
								<SchemaForm
									schema={chunkerParamSchema}
									values={
										selectedChunkerType === currentType
											? { ...currentDefaults, ...chunkerParams }
											: chunkerParams
									}
									onChange={handleChunkerParamChange}
									arrayItemDescriptionFor={(key, value) =>
										selectedChunkerType === 'recursive_token' &&
										key === 'separators'
											? value === ''
												? t('chunker-summary.automaticFallback')
												: formatChunkerSeparator(value, t)
											: undefined
									}
									skipFields={NO_SKIP}
									idPrefix="edit-chunker-param"
									orientation="horizontal"
									className={HORIZONTAL_FIELD_WIDTH}
									labelFor={(key, property) =>
										t(
											`chunker-types.${selectedChunkerType}.params.${key}.label`,
											{ defaultValue: '' },
										) ||
										property.title ||
										undefined
									}
									descriptionFor={(key, property) =>
										t(
											`chunker-types.${selectedChunkerType}.params.${key}.description`,
											{ defaultValue: '' },
										) ||
										property.description ||
										undefined
									}
								/>
							)}
						</>
					)}
					{!canEditChunker && knowledgeBase?.chunker_config && (
						<Field>
							<FieldLabel>{t('dialog-knowledge-base-edit.chunker.label')}</FieldLabel>
							<div className="min-w-0 rounded-lg border border-border bg-muted/30 p-3">
								<ChunkerConfigSummary
									key={knowledgeBase.id}
									config={knowledgeBase.chunker_config}
								/>
							</div>
						</Field>
					)}
					{errorKey && <p className="text-destructive text-sm">{t(errorKey)}</p>}
					{errorMessage && <p className="text-destructive text-sm">{errorMessage}</p>}
				</FieldGroup>
				<DialogFooter>
					<Button
						variant="ghost"
						onClick={() => onOpenChange(false)}
						disabled={submitting}
					>
						<CircleAlert className="size-3.5" />
						{t('common.cancel')}
					</Button>
					<Button onClick={handleSubmit} disabled={submitting}>
						{submitting ? (
							<Loader2 className="size-3.5 animate-spin" />
						) : (
							<CheckCircle className="size-3.5" />
						)}
						{submitting
							? t('common.saving')
							: chunkerChanged
								? t('dialog-knowledge-base-edit.reindex.submit')
								: t('common.save')}
					</Button>
				</DialogFooter>
			</DialogContent>
		</Dialog>
	);
}
