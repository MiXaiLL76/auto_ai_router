package kafkalog

import (
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

const clickhouseDir = "../../clickhouse"

// spendFieldsWithoutColumn lists the SpendEvent fields the reference ClickHouse
// schema does not store in air.spend_logs. ClickHouse drops an unknown key
// without an error, so a field must be listed here on purpose, never by
// accident. Adding a column for one of them means removing it from this list.
var spendFieldsWithoutColumn = []string{
	"attempts", // read by air.attempts_kafka into air.attempts
	"cache_control_outcome",
	"cache_eligibility_source",
	"cache_markers_in_messages",
	"cache_markers_in_system",
	"cache_markers_in_tools",
	"cache_markers_in_ttl_1h",
	"cache_markers_out_messages",
	"cache_markers_out_system",
	"cache_markers_out_tools",
	"cache_markers_out_ttl_1h",
	"deepseek_fetch_calls",
	"deepseek_image_search_calls",
	"deepseek_search_calls",
	"error_code",
	"finish_reason",
	"guardrail_action",
	"input_document_count",
	"input_image_bytes",
	"input_image_count",
	"input_image_formats",
	"input_image_sha256",
	"input_image_url_count",
	"moonshot_fetch_cost",
	"moonshot_fetch_requests",
	"moonshot_search_cost",
	"moonshot_search_pro_cost",
	"moonshot_search_pro_requests",
	"moonshot_search_requests",
	"outcome",
	"output_chars",
	"provider_stop_reason",
	"stop_category",
	"usage_source",
	"user_agent",
	"web_fetch_cost",
	"web_fetch_requests",
}

var columnLine = regexp.MustCompile(`(?m)^\s+([a-z0-9_]+) [A-Z]`)

// tableColumns returns the columns of the last CREATE TABLE of table in sql, or
// nil when sql does not create it.
func tableColumns(sql, table string) []string {
	start := strings.LastIndex(sql, "CREATE TABLE "+table+"\n")
	if start < 0 {
		return nil
	}
	body, _, _ := strings.Cut(sql[start:], "\nENGINE")
	var columns []string
	for _, m := range columnLine.FindAllStringSubmatch(body, -1) {
		columns = append(columns, m[1])
	}
	return columns
}

func readClickhouseFile(t *testing.T, elem ...string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(append([]string{clickhouseDir}, elem...)...))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func migrationFiles(t *testing.T) []string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Join(clickhouseDir, "migrations"))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".sql") {
			names = append(names, e.Name())
		}
	}
	return names // os.ReadDir sorts by name
}

func difference(a, b []string) []string {
	var out []string
	for _, v := range a {
		if !slices.Contains(b, v) {
			out = append(out, v)
		}
	}
	return out
}

func TestSpendEventFieldsMatchClickhouseColumns(t *testing.T) {
	var fields []string
	event := reflect.TypeFor[SpendEvent]()
	for i := range event.NumField() {
		name, _, _ := strings.Cut(event.Field(i).Tag.Get("json"), ",")
		if name != "" && name != "-" {
			fields = append(fields, name)
		}
	}

	initSQL := readClickhouseFile(t, "init", "01_spend_logs.sql")
	for _, table := range []string{"air.spend_logs_kafka", "air.spend_logs"} {
		columns := tableColumns(initSQL, table)
		if len(columns) == 0 {
			t.Fatalf("no columns found for %s", table)
		}
		if d := difference(difference(fields, columns), spendFieldsWithoutColumn); len(d) > 0 {
			t.Errorf("%s has no column for SpendEvent fields %v: add them to the init schema and a new migration, "+
				"or list them in spendFieldsWithoutColumn if they are not meant to be stored", table, d)
		}
		if d := difference(columns, fields); len(d) > 0 {
			t.Errorf("%s has columns %v that SpendEvent does not send", table, d)
		}
		for _, name := range spendFieldsWithoutColumn {
			if slices.Contains(columns, name) || !slices.Contains(fields, name) {
				t.Errorf("remove %q from spendFieldsWithoutColumn: %s has the column or SpendEvent lost the field", name, table)
			}
		}
	}
}

// Two branches can each add migration NNN under different file names, and git
// merges them without a conflict.
func TestClickhouseMigrationNumbersAreSequential(t *testing.T) {
	next := 2 // 01 is the init schema
	for _, name := range migrationFiles(t) {
		prefix, _, _ := strings.Cut(name, "_")
		number, err := strconv.Atoi(prefix)
		if err != nil {
			t.Fatalf("migration %s does not start with a number", name)
		}
		if number != next {
			t.Fatalf("migration %s: expected number %03d; renumber the migration that merges second", name, next)
		}
		next++
	}
}

// The Kafka engine has no ADD COLUMN, so a migration recreates
// air.spend_logs_kafka with the full column list. A migration written against
// an older main silently removes the columns merged in between.
func TestLatestSpendMigrationMatchesInitSchema(t *testing.T) {
	const table = "air.spend_logs_kafka"
	want := tableColumns(readClickhouseFile(t, "init", "01_spend_logs.sql"), table)

	files := migrationFiles(t)
	for _, name := range slices.Backward(files) {
		got := tableColumns(readClickhouseFile(t, "migrations", name), table)
		if got == nil {
			continue
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%s recreates %s with other columns than the init schema: missing %v, extra %v "+
				"(both empty means the order differs)", name, table, difference(want, got), difference(got, want))
		}
		return
	}
	t.Fatalf("no migration creates %s", table)
}
