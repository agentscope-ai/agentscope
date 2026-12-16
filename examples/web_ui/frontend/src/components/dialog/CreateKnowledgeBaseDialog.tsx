import { CircleAlert, Info, Loader2, PlusCircle } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';

import type {
	ChunkerConfig,
	ChunkerInfo,
	EmbeddingModelCard,
	EmbeddingModelConfig,
	JSONSchema,
} from '@/api';
import {
	type SchemaFormValue,
	SchemaForm,
	defaultValuesFromSchema,
} from '@/components/form/SchemaForm';
import { ChunkerSelect } from '@/components/select/ChunkerSelect';
import { DimensionSelect } from '@/components/select/DimensionSelect';
import { EmbeddingSelect } from '@/components/select/EmbeddingSelect';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert.tsx';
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
import { useKbEmbeddingModels } from '@/hooks/useKbEmbeddingModels';
import { useKnowledgeBases } from '@/hooks/useKnowledgeBases';
import { useTranslation } from '@/i18n/useI18n.ts';
import { chunkerRequestParameters } from '@/lib/chunker-parameters';
import { explicitChunkerSeparators, formatChunkerSeparator } from '@/utils/chunker';
import { isStringArray } from '@/utils/common';

interface Props {
	open: boolean;
	onOpenChange: (open: boolean) => void;
	onCreated?: (knowledgeBaseId: string) => void;
	onAddCredential?: () => void;
	/**
	 * Bumped externally (e.g. after a credential is created) to ask the
	 * embedding selector to refetch its options.
	 */
	credentialRefetchTrigger?: number;
}

const NO_SKIP = new Set<string>();
/** Same control width for every label-left field, as in the schedule dialog. */
const HORIZONTAL_FIELD_WIDTH = '[&>[data-orientation=horizontal]>:last-child]:w-48';

interface SelectedEmbedding {
	type: string;
	credentialId: string;
	model: string;
	card: EmbeddingModelCard;
}

export function CreateKnowledgeBaseDialog({
	open,
	onOpenChange,
	onCreated,
	onAddCredential,
	credentialRefetchTrigger,
}: Props) {
	const { t } = useTranslation();
	const { create } = useKnowledgeBases();
	const { providers, policy, loading } = useKbEmbeddingModels(credentialRefetchTrigger);
	const { chunkers } = useChunkers();

	const [name, setName] = useState('');
	const [description, setDescription] = useState('');
	const [selected, setSelected] = useState<SelectedEmbedding | null>(null);
	const [dimension, setDimension] = useState<number | null>(null);
	const [selectedChunkerType, setSelectedChunkerType] = useState<string>('');
	const [chunkerParams, setChunkerParams] = useState<Record<string, SchemaFormValue>>({});
	const [submitting, setSubmitting] = useState(false);
	const [errorKey, setErrorKey] = useState<string | null>(null);

	const selectedChunker = useMemo<ChunkerInfo | null>(
		() => chunkers.find((c) => c.type === selectedChunkerType) ?? null,
		[chunkers, selectedChunkerType],
	);

	const chunkerParamSchema = useMemo<JSONSchema | null>(() => {
		const schema = selectedChunker?.parameter_schema;
		if (!schema) return null;
		if (selectedChunker.type !== 'recursive_token' || !schema.properties?.separators) {
			return schema;
		}
		const { separators } = schema.properties;
		return {
			...schema,
			properties: {
				...schema.properties,
				// Reserve the last slot for the automatic fallback.
				separators: {
					...separators,
					minItems: 0,
					maxItems:
						separators.maxItems === undefined ? undefined : separators.maxItems - 1,
				},
			},
		};
	}, [selectedChunker]);

	const handleSelectChunker = useCallback(
		(type: string) => {
			setSelectedChunkerType(type);
			const info = chunkers.find((c) => c.type === type);
			const schema = info?.parameter_schema;
			const values = schema ? defaultValuesFromSchema(schema, NO_SKIP) : {};
			if (type === 'recursive_token' && isStringArray(values.separators)) {
				values.separators = explicitChunkerSeparators(values.separators);
			}
			setChunkerParams(values);
		},
		[chunkers],
	);

	const handleChunkerParamChange = useCallback((key: string, value: SchemaFormValue) => {
		setChunkerParams((prev) => ({ ...prev, [key]: value }));
	}, []);

	// Default to the first available chunker so the form is submittable
	// without an explicit pick; re-pick when the list changes underneath.
	useEffect(() => {
		if (!open || chunkers.length === 0) return;
		if (!chunkers.some((c) => c.type === selectedChunkerType)) {
			handleSelectChunker(chunkers[0].type);
		}
	}, [open, chunkers, selectedChunkerType, handleSelectChunker]);

	useEffect(() => {
		if (!open) {
			setName('');
			setDescription('');
			setSelected(null);
			setDimension(null);
			setSelectedChunkerType('');
			setChunkerParams({});
			setErrorKey(null);
			setSubmitting(false);
		}
	}, [open]);

	const dimensionOptions = useMemo<number[] | null>(() => {
		if (!selected) return null;
		const sd = selected.card.supported_dimensions;
		return sd && sd.length > 0 ? sd : [selected.card.dimensions];
	}, [selected]);

	const handleSelectEmbedding = (sel: SelectedEmbedding) => {
		setSelected(sel);
		const sd = sel.card.supported_dimensions;
		const defaultDim =
			sd && sd.length > 0
				? sd.includes(sel.card.dimensions)
					? sel.card.dimensions
					: sd[0]
				: sel.card.dimensions;
		setDimension(defaultDim);
	};

	const handleSubmit = async () => {
		if (!name.trim()) {
			setErrorKey('dialog-knowledge-base-create.errors.nameRequired');
			return;
		}
		if (!selected) {
			setErrorKey('dialog-knowledge-base-create.errors.embeddingRequired');
			return;
		}
		if (dimension == null || dimension <= 0) {
			setErrorKey('dialog-knowledge-base-create.errors.dimensionRequired');
			return;
		}
		if (!selectedChunkerType) {
			setErrorKey('dialog-knowledge-base-create.errors.chunkerRequired');
			return;
		}
		setErrorKey(null);
		setSubmitting(true);
		try {
			const config: EmbeddingModelConfig = {
				type: selected.type,
				credential_id: selected.credentialId,
				model: selected.model,
				dimensions: dimension,
				parameters: {},
			};
			const params: Record<string, SchemaFormValue> = {};
			for (const [k, v] of Object.entries(chunkerParams)) {
				if (v !== undefined && v !== null && v !== '') params[k] = v;
			}
			if (
				selectedChunkerType === 'recursive_token' &&
				isStringArray(chunkerParams.separators)
			) {
				// Empty editor rows are drafts; the fallback is always last.
				params.separators = [
					...chunkerParams.separators.filter((value) => value !== ''),
					'',
				];
			}
			const chunkerConfig: ChunkerConfig = {
				type: selectedChunkerType,
				parameters: chunkerRequestParameters(chunkerParamSchema, {}, params),
			};
			const knowledgeBaseId = await create({
				name: name.trim(),
				description: description.trim(),
				embedding_model_config: config,
				chunker_config: chunkerConfig,
			});
			onCreated?.(knowledgeBaseId);
			onOpenChange(false);
		} finally {
			setSubmitting(false);
		}
	};

	const isLockedPolicy = policy && policy.kind !== 'any';
	const noCompatibleModels = !loading && providers.length === 0;

	return (
		<Dialog open={open} onOpenChange={onOpenChange}>
			<DialogContent className="max-h-[calc(100vh-2rem)] !w-[calc(100vw-2rem)] !max-w-[500px] overflow-y-auto">
				<DialogHeader>
					<DialogTitle>{t('dialog-knowledge-base-create.title')}</DialogTitle>
					<DialogDescription>
						{t('dialog-knowledge-base-create.description')}
					</DialogDescription>
				</DialogHeader>

				{isLockedPolicy && policy?.dimension != null && (
					<Alert>
						<Info className="size-4" />
						<AlertTitle>
							{t('dialog-knowledge-base-create.policy.lockedTitle', {
								dimension: policy.dimension,
							})}
						</AlertTitle>
						<AlertDescription>
							{t('dialog-knowledge-base-create.policy.lockedDescription', {
								dimension: policy.dimension,
							})}
						</AlertDescription>
					</Alert>
				)}

				{noCompatibleModels && (
					<Alert variant="destructive">
						<CircleAlert className="size-4" />
						<AlertTitle>
							{t('dialog-knowledge-base-create.policy.noCompatibleTitle')}
						</AlertTitle>
						<AlertDescription>
							{isLockedPolicy && policy?.dimension != null
								? t('dialog-knowledge-base-create.policy.noCompatibleLocked', {
										dimension: policy.dimension,
									})
								: t('dialog-knowledge-base-create.policy.noCompatibleAny')}
						</AlertDescription>
					</Alert>
				)}

				<FieldGroup className={HORIZONTAL_FIELD_WIDTH}>
					<Field>
						<FieldLabel>{t('dialog-knowledge-base-create.name.label')}</FieldLabel>
						<Input
							value={name}
							onChange={(e) => setName(e.target.value)}
							placeholder={t('dialog-knowledge-base-create.name.placeholder')}
							disabled={submitting}
						/>
					</Field>
					<Field>
						<FieldLabel>
							{t('dialog-knowledge-base-create.descriptionField.label')}
						</FieldLabel>
						<Textarea
							value={description}
							onChange={(e) => setDescription(e.target.value)}
							placeholder={t(
								'dialog-knowledge-base-create.descriptionField.placeholder',
							)}
							disabled={submitting}
							rows={3}
						/>
					</Field>

					<Separator />

					<Field orientation="horizontal">
						<FieldLabel>
							{t('dialog-knowledge-base-create.embeddingModel.label')}
						</FieldLabel>
						<EmbeddingSelect
							value={
								selected
									? {
											type: selected.type,
											credential_id: selected.credentialId,
											model: selected.model,
										}
									: null
							}
							providers={providers}
							loading={loading}
							onChange={handleSelectEmbedding}
							onAddCredential={onAddCredential}
						/>
					</Field>
					<Field orientation="horizontal">
						<FieldLabel>{t('dialog-knowledge-base-create.dimension.label')}</FieldLabel>
						<DimensionSelect
							value={dimension}
							options={dimensionOptions}
							onChange={setDimension}
							disabled={submitting}
						/>
					</Field>

					{chunkers.length > 0 && (
						<>
							<Separator />

							<Field orientation="horizontal">
								<FieldLabel>
									{t('dialog-knowledge-base-create.chunker.label')}
								</FieldLabel>
								<ChunkerSelect
									value={selectedChunkerType}
									chunkers={chunkers}
									onChange={handleSelectChunker}
									disabled={submitting}
								/>
							</Field>

							{chunkerParamSchema && (
								<SchemaForm
									schema={chunkerParamSchema}
									values={chunkerParams}
									onChange={handleChunkerParamChange}
									arrayItemDescriptionFor={(key, value) =>
										selectedChunkerType === 'recursive_token' &&
										key === 'separators'
											? value === ''
												? t('chunker-summary.enterSeparator')
												: formatChunkerSeparator(value, t)
											: undefined
									}
									skipFields={NO_SKIP}
									idPrefix="chunker-param"
									orientation="horizontal"
									className={HORIZONTAL_FIELD_WIDTH}
									labelFor={(key, prop) =>
										t(
											`chunker-types.${selectedChunkerType}.params.${key}.label`,
											{ defaultValue: '' },
										) ||
										prop.title ||
										undefined
									}
									descriptionFor={(key, prop) =>
										t(
											`chunker-types.${selectedChunkerType}.params.${key}.description`,
											{ defaultValue: '' },
										) ||
										prop.description ||
										undefined
									}
								/>
							)}
							{selectedChunkerType === 'recursive_token' && (
								<p className="text-xs text-muted-foreground">
									{t('chunker-summary.automaticFallback')}
								</p>
							)}
						</>
					)}

					{errorKey && <p className="text-destructive text-sm">{t(errorKey)}</p>}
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
					<Button onClick={handleSubmit} disabled={submitting || noCompatibleModels}>
						{submitting ? (
							<Loader2 className="size-3.5 animate-spin" />
						) : (
							<PlusCircle className="size-3.5" />
						)}
						{submitting ? t('common.creating') : t('common.create')}
					</Button>
				</DialogFooter>
			</DialogContent>
		</Dialog>
	);
}
