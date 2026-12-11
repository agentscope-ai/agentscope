import { type ReactNode, useState } from 'react';

export function LazyDetails({
	className,
	summaryClassName,
	summary,
	children,
}: {
	className?: string;
	summaryClassName: string;
	summary: ReactNode;
	children: () => ReactNode;
}) {
	const [open, setOpen] = useState(false);
	return (
		<details
			className={className}
			onToggle={(event) => {
				if (event.target === event.currentTarget) setOpen(event.currentTarget.open);
			}}
		>
			<summary className={summaryClassName}>{summary}</summary>
			{open && children()}
		</details>
	);
}
