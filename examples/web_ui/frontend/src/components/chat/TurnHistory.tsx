import { getTextContent, type Msg } from '@agentscope-ai/agentscope/message';
import { useId, useMemo, useRef, useState } from 'react';

import { Button } from '@/components/ui/button';
import { useMessageScroller } from '@/components/ui/message-scroller';
import { Popover, PopoverAnchor, PopoverContent } from '@/components/ui/popover';
import { useTranslation } from '@/i18n/useI18n';
import { cn } from '@/lib/utils';

interface Turn {
	user: Msg;
	replies: Msg[];
}

function collectTurns(messages: Msg[]): Turn[] {
	const turns: Turn[] = [];
	for (const message of messages) {
		if (message.role === 'user') {
			turns.push({ user: message, replies: [] });
		} else if (message.role === 'assistant') {
			turns.at(-1)?.replies.push(message);
		}
	}
	return turns;
}

function excerpt(message: Msg): string {
	const text = getTextContent(message, ' ')?.trim();
	if (text) return text;
	return message.content
		.filter((block) => block.type === 'data')
		.map((block) => block.name || block.source.media_type)
		.join(', ');
}

export function TurnHistory({ messages }: { messages: Msg[] }) {
	const { t } = useTranslation();
	const { scrollToMessage } = useMessageScroller();
	const turns = useMemo(() => collectTurns(messages), [messages]);
	const [preview, setPreview] = useState<{
		button: HTMLButtonElement;
		touch: boolean;
	} | null>(null);
	const navRef = useRef<HTMLElement>(null);
	const touchPress = useRef(false);
	const descriptionId = useId();
	const index = preview ? turns.findIndex((turn) => turn.user.id === preview.button.value) : -1;
	const active = turns[index];
	const jump = (id: string) => {
		scrollToMessage(id, { align: 'start', behavior: 'instant' });
		setPreview(null);
	};

	if (!turns.length) return null;
	return (
		<nav
			ref={navRef}
			aria-label={t('chat.history.label')}
			className="no-scrollbar max-h-full shrink-0 self-center overflow-y-auto overscroll-contain"
			onPointerLeave={(event) => {
				if (event.pointerType === 'mouse') setPreview(null);
			}}
		>
			<Popover open={!!active} onOpenChange={(open) => !open && setPreview(null)}>
				{preview && <PopoverAnchor virtualRef={{ current: preview.button }} />}
				{turns.map(({ user }, i) => (
					<button
						key={user.id}
						type="button"
						value={user.id}
						aria-label={t('chat.history.turn', { number: i + 1 })}
						aria-describedby={i === index ? descriptionId : undefined}
						className="flex h-4 w-8 items-center rounded-sm pl-1 focus-visible:outline-ring focus-visible:-outline-offset-2 pointer-coarse:h-8"
						onPointerEnter={(event) => {
							if (event.pointerType === 'mouse') {
								setPreview({ button: event.currentTarget, touch: false });
							}
						}}
						onPointerDown={(event) => {
							touchPress.current = event.pointerType !== 'mouse';
						}}
						onFocus={(event) => {
							if (event.currentTarget.matches(':focus-visible')) {
								setPreview({ button: event.currentTarget, touch: false });
							}
						}}
						onClick={(event) => {
							if (event.detail && touchPress.current) {
								setPreview({ button: event.currentTarget, touch: true });
							} else {
								jump(user.id);
							}
						}}
					>
						<span
							aria-hidden="true"
							className={cn(
								'h-0.5 w-2 rounded-full bg-muted-foreground/50 transition-[width,background-color] duration-150 motion-reduce:transition-none',
								index >= 0 && Math.abs(index - i) === 1 && 'w-3.5',
								i === index && 'w-5 bg-foreground',
							)}
						/>
					</button>
				))}
				{active && (
					<PopoverContent
						side="right"
						sideOffset={0}
						collisionPadding={8}
						hideWhenDetached
						aria-label={t('chat.history.turn', { number: index + 1 })}
						onOpenAutoFocus={(event) => event.preventDefault()}
						onCloseAutoFocus={(event) => event.preventDefault()}
						onInteractOutside={(event) => {
							const target = event.target;
							if (
								target instanceof Element &&
								navRef.current?.contains(target.closest('button'))
							) {
								event.preventDefault();
							}
						}}
						className="w-72 max-w-[calc(100vw-3rem)] gap-2 p-3 motion-reduce:animate-none"
					>
						<div id={descriptionId} className="grid gap-2 text-sm">
							<p className="line-clamp-2 font-bold wrap-anywhere text-foreground">
								{excerpt(active.user) || t('chat.history.noText')}
							</p>
							<p className="line-clamp-3 wrap-anywhere">
								{active.replies.map(excerpt).filter(Boolean).join(' ') ||
									t('chat.history.noReplyText')}
							</p>
						</div>
						{preview?.touch && (
							<Button
								size="sm"
								variant="secondary"
								onClick={() => jump(active.user.id)}
							>
								{t('chat.history.jump')}
							</Button>
						)}
					</PopoverContent>
				)}
			</Popover>
		</nav>
	);
}
