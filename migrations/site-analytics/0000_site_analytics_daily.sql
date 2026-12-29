CREATE TABLE `site_analytics_daily` (
	`day` text NOT NULL,
	`site` text NOT NULL,
	`report` text NOT NULL,
	`label` text NOT NULL,
	`origin` text NOT NULL,
	`views` integer NOT NULL,
	`visitors` integer,
	PRIMARY KEY(`site`, `report`, `day`, `label`, `origin`)
) WITHOUT ROWID;
--> statement-breakpoint
CREATE TABLE `site_analytics_state` (
	`key` text PRIMARY KEY NOT NULL,
	`value` text NOT NULL
) WITHOUT ROWID;
