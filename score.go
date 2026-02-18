package main

import (
	"archive/tar"
	"bufio"
	"compress/gzip"
	"crypto/tls"
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
)

const (
	labelHam  uint8 = 0
	labelSpam uint8 = 1
)

var (
	datasets = []string{"enron1", "enron2", "enron3", "enron4", "enron5", "enron6"}
	dateRe   = regexp.MustCompile(`\d+\.(\d{4}-\d{2}-\d{2})`)
)

type CorpusSOA struct {
	Subjects []string
	Messages []string
	Labels   []uint8
	Dates    []string
}

func (c *CorpusSOA) Append(subject, message string, label uint8, date string) {
	c.Subjects = append(c.Subjects, subject)
	c.Messages = append(c.Messages, message)
	c.Labels = append(c.Labels, label)
	c.Dates = append(c.Dates, date)
}

func (c *CorpusSOA) Len() int { return len(c.Labels) }

type Model struct {
	RowsTotal       int
	SpamDocs        int
	HamDocs         int
	SpamTokensTotal int
	HamTokensTotal  int
	VocabSize       int
	FeatureCount    int
	MinToken        int
	MinDocFreq      int
	SpamTFCount     map[string]int
	HamTFCount      map[string]int
	SpamDocCount    map[string]int
	HamDocCount     map[string]int
}

type ScoreReport struct {
	Variant    string  `json:"variant"`
	Label      string  `json:"label"`
	SpamProb   float64 `json:"spam_prob"`
	HamProb    float64 `json:"ham_prob"`
	SpamLog    float64 `json:"spam_log"`
	HamLog     float64 `json:"ham_log"`
	TokenCount int     `json:"token_count"`
}

type partialStats struct {
	spamTF map[string]int
	hamTF  map[string]int
	spamDF map[string]int
	hamDF  map[string]int
}

type igPair struct {
	token string
	ig    float64
}

type fileSpec struct {
	Path  string
	Label uint8
}

type mailRow struct {
	Subject string
	Message string
	Label   uint8
	Date    string
}

func main() {
	if len(os.Args) < 2 {
		printRootUsage()
		os.Exit(2)
	}

	switch os.Args[1] {
	case "download":
		if err := cmdDownload(os.Args[2:]); err != nil {
			fatal(err)
		}
	case "train":
		if err := cmdTrain(os.Args[2:]); err != nil {
			fatal(err)
		}
	case "score":
		if err := cmdScore(os.Args[2:]); err != nil {
			fatal(err)
		}
	default:
		printRootUsage()
		os.Exit(2)
	}
}

func printRootUsage() {
	fmt.Fprintf(os.Stderr, "Usage: %s <download|train|score> [options]\n", filepath.Base(os.Args[0]))
}

func cmdDownload(args []string) error {
	fs := flag.NewFlagSet("download", flag.ContinueOnError)
	rawDir := fs.String("raw-dir", "raw_data", "directory for archives/extracted data")
	outCSV := fs.String("csv", "enron_spam_data.csv", "output CSV path")
	urlBase := fs.String("url-base", "http://www.aueb.gr/users/ion/data/enron-spam/preprocessed", "dataset base URL")
	downloadOnly := fs.Bool("download-only", false, "only download and extract archives")
	workers := fs.Int("workers", runtime.NumCPU(), "concurrent workers for parsing messages")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *workers < 1 {
		*workers = 1
	}

	raw := filepath.Clean(*rawDir)
	if err := os.MkdirAll(raw, 0o755); err != nil {
		return err
	}

	fmt.Printf("Beginning download of email dataset from %s ...\n", *urlBase)
	if err := downloadArchives(raw, strings.TrimRight(*urlBase, "/")); err != nil {
		return err
	}
	if err := extractArchives(raw); err != nil {
		return err
	}
	if *downloadOnly {
		fmt.Println("Download/unpack complete (--download-only).")
		return nil
	}

	root := resolveDatasetRoot(raw)
	fmt.Println("All archives downloaded and unpacked. Beginning processing of email text files.")
	rows, ham, spam, err := buildCSVFromRaw(root, *outCSV, *workers)
	if err != nil {
		return err
	}

	fmt.Printf("\nData processed and saved to file: %s\n", *outCSV)
	fmt.Println("Mails contained in data:")
	fmt.Printf("Total: %d\n", rows)
	fmt.Printf("ham:   %d\n", ham)
	fmt.Printf("spam:  %d\n", spam)
	return nil
}

func downloadArchives(rawDir, baseURL string) error {
	client := &http.Client{
		Transport: &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}, // source host has cert issues
	}

	for _, ds := range datasets {
		archive := filepath.Join(rawDir, ds+".tar.gz")
		if _, err := os.Stat(archive); err == nil {
			fmt.Printf("Archive already exists: %s\n", archive)
			continue
		}

		url := baseURL + "/" + ds + ".tar.gz"
		fmt.Printf("Downloading archive: %s ...\n", ds)
		resp, err := client.Get(url)
		if err != nil {
			return err
		}
		if resp.StatusCode != http.StatusOK {
			resp.Body.Close()
			return fmt.Errorf("download failed for %s: status %d", ds, resp.StatusCode)
		}
		out, err := os.Create(archive)
		if err != nil {
			resp.Body.Close()
			return err
		}
		_, cErr := io.Copy(out, resp.Body)
		rErr := resp.Body.Close()
		oErr := out.Close()
		if cErr != nil {
			return cErr
		}
		if rErr != nil {
			return rErr
		}
		if oErr != nil {
			return oErr
		}
		fmt.Printf("...done! Archive saved to: %s\n", archive)
	}
	return nil
}

func extractArchives(rawDir string) error {
	for _, ds := range datasets {
		archive := filepath.Join(rawDir, ds+".tar.gz")
		targetDir := filepath.Join(rawDir, ds)
		if _, err := os.Stat(targetDir); err == nil {
			fmt.Printf("Archive already unpacked at: %s\n", targetDir)
			continue
		}
		fmt.Printf("Unpacking contents of %s archive ...\n", ds)
		if err := untarGz(archive, rawDir); err != nil {
			return err
		}
		fmt.Printf("...done! Archive unpacked to: %s\n", targetDir)
	}
	return nil
}

func untarGz(src, dest string) error {
	f, err := os.Open(src)
	if err != nil {
		return err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()

	tr := tar.NewReader(gz)
	destAbs, _ := filepath.Abs(dest)
	destAbs = filepath.Clean(destAbs) + string(os.PathSeparator)

	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}

		target := filepath.Join(dest, hdr.Name)
		targetAbs, _ := filepath.Abs(target)
		targetAbs = filepath.Clean(targetAbs)
		if !strings.HasPrefix(targetAbs, destAbs) {
			return fmt.Errorf("unsafe archive path: %s", hdr.Name)
		}

		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(targetAbs, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(targetAbs), 0o755); err != nil {
				return err
			}
			out, err := os.Create(targetAbs)
			if err != nil {
				return err
			}
			if _, err := io.Copy(out, tr); err != nil {
				out.Close()
				return err
			}
			if err := out.Close(); err != nil {
				return err
			}
		}
	}
	return nil
}

func resolveDatasetRoot(rawDir string) string {
	if hasAllDatasets(rawDir) {
		return rawDir
	}
	nested := filepath.Join(rawDir, "raw_data")
	if hasAllDatasets(nested) {
		return nested
	}
	return rawDir
}

func hasAllDatasets(root string) bool {
	for _, ds := range datasets {
		if st, err := os.Stat(filepath.Join(root, ds)); err != nil || !st.IsDir() {
			return false
		}
	}
	return true
}

func buildCSVFromRaw(root, outCSV string, workers int) (rows, ham, spam int, err error) {
	specs, err := collectFileSpecs(root)
	if err != nil {
		return 0, 0, 0, err
	}

	parsed, err := parseFilesConcurrent(specs, workers)
	if err != nil {
		return 0, 0, 0, err
	}

	f, err := os.Create(outCSV)
	if err != nil {
		return 0, 0, 0, err
	}
	defer f.Close()

	w := csv.NewWriter(f)
	defer w.Flush()
	if err := w.Write([]string{"", "Subject", "Message", "Spam/Ham", "Date"}); err != nil {
		return 0, 0, 0, err
	}

	for i, row := range parsed {
		label := "ham"
		if row.Label == labelSpam {
			label = "spam"
			spam++
		} else {
			ham++
		}
		if err := w.Write([]string{strconv.Itoa(i), row.Subject, row.Message, label, row.Date}); err != nil {
			return 0, 0, 0, err
		}
	}
	if err := w.Error(); err != nil {
		return 0, 0, 0, err
	}
	return len(parsed), ham, spam, nil
}

func collectFileSpecs(root string) ([]fileSpec, error) {
	specs := make([]fileSpec, 0, 40000)
	for _, ds := range datasets {
		for _, l := range []struct {
			name  string
			label uint8
		}{{"ham", labelHam}, {"spam", labelSpam}} {
			dir := filepath.Join(root, ds, l.name)
			ents, err := os.ReadDir(dir)
			if err != nil {
				if errors.Is(err, os.ErrNotExist) {
					continue
				}
				return nil, err
			}
			sort.Slice(ents, func(i, j int) bool { return ents[i].Name() < ents[j].Name() })
			for _, e := range ents {
				if e.IsDir() {
					continue
				}
				specs = append(specs, fileSpec{Path: filepath.Join(dir, e.Name()), Label: l.label})
			}
		}
	}
	return specs, nil
}

func parseFilesConcurrent(specs []fileSpec, workers int) ([]mailRow, error) {
	type result struct {
		i   int
		row mailRow
		err error
	}
	jobs := make(chan int, workers*2)
	outs := make(chan result, workers*2)

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				subj, msg, err := readMail(specs[i].Path)
				if err != nil {
					outs <- result{i: i, err: err}
					continue
				}
				outs <- result{
					i: i,
					row: mailRow{
						Subject: subj,
						Message: msg,
						Label:   specs[i].Label,
						Date:    extractDate(filepath.Base(specs[i].Path)),
					},
				}
			}
		}()
	}

	go func() {
		for i := range specs {
			jobs <- i
		}
		close(jobs)
		wg.Wait()
		close(outs)
	}()

	rows := make([]mailRow, len(specs))
	for r := range outs {
		if r.err != nil {
			return nil, r.err
		}
		rows[r.i] = r.row
	}
	return rows, nil
}

func readMail(path string) (subject, message string, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", "", err
	}
	text := latin1ToUTF8(b)
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")

	head, tail, ok := strings.Cut(text, "\n")
	subject = strings.TrimPrefix(strings.TrimPrefix(head, "Subject: "), "subject: ")
	if ok {
		message = tail
	}
	return subject, message, nil
}

func latin1ToUTF8(b []byte) string {
	var sb strings.Builder
	sb.Grow(len(b))
	for _, c := range b {
		sb.WriteRune(rune(c))
	}
	return sb.String()
}

func extractDate(name string) string {
	m := dateRe.FindStringSubmatch(name)
	if len(m) == 2 {
		return m[1]
	}
	return ""
}

func cmdTrain(args []string) error {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	csvPath := fs.String("csv", "enron_spam_data.csv", "input CSV path")
	modelPath := fs.String("model", "bayes_model.tsv", "output model path")
	minToken := fs.Int("min-token", 3, "minimum token length")
	featureCount := fs.Int("feature-count", 3000, "max features to keep")
	minDocFreq := fs.Int("min-doc-freq", 5, "minimum document frequency")
	workers := fs.Int("workers", runtime.NumCPU(), "concurrent tokenizer workers")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *workers < 1 {
		*workers = 1
	}

	corpus, err := loadCSVToSOA(*csvPath)
	if err != nil {
		return err
	}

	stats, err := collectStatsConcurrent(corpus, *minToken, *workers)
	if err != nil {
		return err
	}
	rowsTotal := stats.spamDocs + stats.hamDocs
	if rowsTotal == 0 {
		return errors.New("no training rows found")
	}

	selected := selectFeatures(stats, *minDocFreq, *featureCount)
	if err := writeModel(*modelPath, *minToken, *minDocFreq, selected, stats); err != nil {
		return err
	}

	fmt.Printf("Wrote model to %s\n", *modelPath)
	fmt.Printf("rows_total=%d spam_docs=%d ham_docs=%d\n", rowsTotal, stats.spamDocs, stats.hamDocs)
	fmt.Printf("selected_features=%d min_doc_freq=%d min_token=%d\n", len(selected), *minDocFreq, *minToken)
	return nil
}

type trainStats struct {
	spamDocs int
	hamDocs  int
	spamTF   map[string]int
	hamTF    map[string]int
	spamDF   map[string]int
	hamDF    map[string]int
}

func loadCSVToSOA(path string) (*CorpusSOA, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	r := csv.NewReader(f)
	r.FieldsPerRecord = -1
	r.ReuseRecord = true

	header, err := r.Read()
	if err == io.EOF {
		return nil, errors.New("CSV appears empty")
	}
	if err != nil {
		return nil, err
	}

	idx := map[string]int{}
	for i, h := range header {
		idx[h] = i
	}
	for _, need := range []string{"Subject", "Message", "Spam/Ham", "Date"} {
		if _, ok := idx[need]; !ok {
			return nil, fmt.Errorf("missing required columns: %s", need)
		}
	}

	soa := &CorpusSOA{}
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		labelStr := strings.ToLower(strings.TrimSpace(rec[idx["Spam/Ham"]]))
		if labelStr != "spam" && labelStr != "ham" {
			continue
		}
		label := labelHam
		if labelStr == "spam" {
			label = labelSpam
		}
		soa.Append(rec[idx["Subject"]], rec[idx["Message"]], label, rec[idx["Date"]])
	}
	return soa, nil
}

func collectStatsConcurrent(c *CorpusSOA, minToken, workers int) (trainStats, error) {
	jobs := make(chan int, workers*2)
	outs := make(chan partialStats, workers)

	spamDocs, hamDocs := 0, 0
	for _, l := range c.Labels {
		if l == labelSpam {
			spamDocs++
		} else {
			hamDocs++
		}
	}

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			local := partialStats{
				spamTF: map[string]int{},
				hamTF:  map[string]int{},
				spamDF: map[string]int{},
				hamDF:  map[string]int{},
			}
			for i := range jobs {
				label := c.Labels[i]
				tokens := tokenize(c.Subjects[i]+" "+c.Messages[i], minToken)
				seen := map[string]struct{}{}
				if label == labelSpam {
					for _, t := range tokens {
						local.spamTF[t]++
						seen[t] = struct{}{}
					}
					for t := range seen {
						local.spamDF[t]++
					}
				} else {
					for _, t := range tokens {
						local.hamTF[t]++
						seen[t] = struct{}{}
					}
					for t := range seen {
						local.hamDF[t]++
					}
				}
			}
			outs <- local
		}()
	}

	go func() {
		for i := 0; i < c.Len(); i++ {
			jobs <- i
		}
		close(jobs)
		wg.Wait()
		close(outs)
	}()

	stats := trainStats{
		spamDocs: spamDocs,
		hamDocs:  hamDocs,
		spamTF:   map[string]int{},
		hamTF:    map[string]int{},
		spamDF:   map[string]int{},
		hamDF:    map[string]int{},
	}

	for p := range outs {
		mergeCounts(stats.spamTF, p.spamTF)
		mergeCounts(stats.hamTF, p.hamTF)
		mergeCounts(stats.spamDF, p.spamDF)
		mergeCounts(stats.hamDF, p.hamDF)
	}

	return stats, nil
}

func mergeCounts(dst, src map[string]int) {
	for k, v := range src {
		dst[k] += v
	}
}

func entropy(a, b int) float64 {
	n := a + b
	if n == 0 {
		return 0
	}
	out := 0.0
	for _, x := range []int{a, b} {
		if x == 0 {
			continue
		}
		p := float64(x) / float64(n)
		out -= p * math.Log2(p)
	}
	return out
}

func informationGain(token string, stats trainStats, hc float64) float64 {
	n11 := stats.spamDF[token]
	n10 := stats.hamDF[token]
	n01 := stats.spamDocs - n11
	n00 := stats.hamDocs - n10

	n1 := n11 + n10
	n0 := n01 + n00
	rows := stats.spamDocs + stats.hamDocs

	cond1 := entropy(n11, n10)
	cond0 := entropy(n01, n00)

	return hc - (float64(n1)/float64(rows))*cond1 - (float64(n0)/float64(rows))*cond0
}

func selectFeatures(stats trainStats, minDocFreq, featureCount int) []string {
	globalDF := map[string]int{}
	for t, v := range stats.spamDF {
		globalDF[t] += v
	}
	for t, v := range stats.hamDF {
		globalDF[t] += v
	}

	hc := entropy(stats.spamDocs, stats.hamDocs)
	pairs := make([]igPair, 0, len(globalDF))
	for t, df := range globalDF {
		if df < minDocFreq {
			continue
		}
		pairs = append(pairs, igPair{token: t, ig: informationGain(t, stats, hc)})
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].ig != pairs[j].ig {
			return pairs[i].ig > pairs[j].ig
		}
		return pairs[i].token < pairs[j].token
	})
	if len(pairs) > featureCount {
		pairs = pairs[:featureCount]
	}

	selected := make([]string, 0, len(pairs))
	for _, p := range pairs {
		selected = append(selected, p.token)
	}
	return selected
}

func writeModel(path string, minToken, minDocFreq int, selected []string, stats trainStats) error {
	out, err := os.Create(path)
	if err != nil {
		return err
	}
	defer out.Close()
	bw := bufio.NewWriter(out)
	defer bw.Flush()

	spamTotal := 0
	hamTotal := 0
	for _, t := range selected {
		spamTotal += stats.spamTF[t]
		hamTotal += stats.hamTF[t]
	}
	rows := stats.spamDocs + stats.hamDocs

	fmt.Fprintf(bw, "meta\trows_total\t%d\n", rows)
	fmt.Fprintf(bw, "meta\tspam_docs\t%d\n", stats.spamDocs)
	fmt.Fprintf(bw, "meta\tham_docs\t%d\n", stats.hamDocs)
	fmt.Fprintf(bw, "meta\tspam_tokens_total\t%d\n", spamTotal)
	fmt.Fprintf(bw, "meta\tham_tokens_total\t%d\n", hamTotal)
	fmt.Fprintf(bw, "meta\tvocab_size\t%d\n", len(selected))
	fmt.Fprintf(bw, "meta\tfeature_count\t%d\n", len(selected))
	fmt.Fprintf(bw, "meta\tmin_token\t%d\n", minToken)
	fmt.Fprintf(bw, "meta\tmin_doc_freq\t%d\n", minDocFreq)

	for _, t := range selected {
		fmt.Fprintf(bw, "tok\t%s\t%d\t%d\t%d\t%d\n", t, stats.spamTF[t], stats.hamTF[t], stats.spamDF[t], stats.hamDF[t])
	}
	return nil
}

func cmdScore(args []string) error {
	fs := flag.NewFlagSet("score", flag.ContinueOnError)
	modelPath := fs.String("model", "bayes_model.tsv", "path to model file")
	text := fs.String("text", "", "message text to score")
	format := fs.String("format", "csv", "output format: csv|pretty|json")
	variant := fs.String("variant", "tf", "classifier variant: tf|bool|legacy")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *format != "csv" && *format != "pretty" && *format != "json" {
		return errors.New("--format must be csv|pretty|json")
	}
	if *variant != "tf" && *variant != "bool" && *variant != "legacy" {
		return errors.New("--variant must be tf|bool|legacy")
	}

	m, err := loadModel(*modelPath)
	if err != nil {
		return err
	}
	msg, err := readInput(*text)
	if err != nil {
		return err
	}

	hasDocFreq := len(m.SpamDocCount) > 0 || len(m.HamDocCount) > 0
	if (*variant == "tf" || *variant == "bool") && !hasDocFreq {
		fmt.Fprintln(os.Stderr, "warning: model has no document-frequency stats; using legacy classifier")
		*variant = "legacy"
	}

	var label string
	var sLog, hLog, sProb float64
	var tokN int
	switch *variant {
	case "tf":
		label, sLog, hLog, sProb, tokN = classifyTfPaper(m, msg)
	case "bool":
		label, sLog, hLog, sProb, tokN = classifyBoolPaper(m, msg)
	default:
		label, sLog, hLog, sProb, tokN = classifyLegacy(m, msg)
	}

	report := ScoreReport{
		Variant:    *variant,
		Label:      label,
		SpamProb:   sProb,
		HamProb:    1 - sProb,
		SpamLog:    sLog,
		HamLog:     hLog,
		TokenCount: tokN,
	}

	switch *format {
	case "csv":
		renderCSV(report)
	case "pretty":
		renderPretty(report)
	case "json":
		renderJSON(report)
	}
	return nil
}

func loadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	m := &Model{
		SpamTFCount:  map[string]int{},
		HamTFCount:   map[string]int{},
		SpamDocCount: map[string]int{},
		HamDocCount:  map[string]int{},
		MinToken:     3,
	}

	s := bufio.NewScanner(f)
	for s.Scan() {
		parts := strings.Split(s.Text(), "\t")
		if len(parts) < 3 {
			continue
		}
		switch parts[0] {
		case "meta":
			if len(parts) != 3 {
				continue
			}
			v, _ := strconv.Atoi(parts[2])
			switch parts[1] {
			case "rows_total":
				m.RowsTotal = v
			case "spam_docs":
				m.SpamDocs = v
			case "ham_docs":
				m.HamDocs = v
			case "spam_tokens_total":
				m.SpamTokensTotal = v
			case "ham_tokens_total":
				m.HamTokensTotal = v
			case "vocab_size":
				m.VocabSize = v
			case "feature_count":
				m.FeatureCount = v
			case "min_token":
				m.MinToken = v
			case "min_doc_freq":
				m.MinDocFreq = v
			}
		case "tok":
			if len(parts) != 4 && len(parts) != 6 {
				continue
			}
			t := parts[1]
			sc, _ := strconv.Atoi(parts[2])
			hc, _ := strconv.Atoi(parts[3])
			m.SpamTFCount[t] = sc
			m.HamTFCount[t] = hc
			if len(parts) == 6 {
				sd, _ := strconv.Atoi(parts[4])
				hd, _ := strconv.Atoi(parts[5])
				m.SpamDocCount[t] = sd
				m.HamDocCount[t] = hd
			}
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}
	if m.RowsTotal == 0 || m.VocabSize == 0 {
		return nil, errors.New("invalid model: missing required metadata")
	}
	if m.FeatureCount == 0 {
		m.FeatureCount = m.VocabSize
	}
	return m, nil
}

func normalize(text string) string {
	var b strings.Builder
	b.Grow(len(text))
	lastSpace := true
	for i := 0; i < len(text); i++ {
		c := text[i]
		if c == '\r' || c == '\n' || c == '\t' || c == ' ' {
			if !lastSpace {
				b.WriteByte(' ')
				lastSpace = true
			}
			continue
		}
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		b.WriteByte(c)
		lastSpace = false
	}
	out := b.String()
	if strings.HasSuffix(out, " ") {
		out = out[:len(out)-1]
	}
	return out
}

func tokenize(text string, minLen int) []string {
	text = normalize(text)
	out := make([]string, 0, 64)
	start := -1
	for i := 0; i < len(text); i++ {
		c := text[i]
		isTok := (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\''
		if isTok {
			if start == -1 {
				start = i
			}
			continue
		}
		if start != -1 {
			if i-start >= minLen {
				out = append(out, text[start:i])
			}
			start = -1
		}
	}
	if start != -1 && len(text)-start >= minLen {
		out = append(out, text[start:])
	}
	return out
}

func classifyLegacy(m *Model, text string) (label string, spamLog, hamLog, spamProb float64, tokenCount int) {
	toks := tokenize(text, m.MinToken)
	tokenCount = len(toks)

	spamPrior := float64(m.SpamDocs+1) / float64(m.RowsTotal+2)
	hamPrior := float64(m.HamDocs+1) / float64(m.RowsTotal+2)
	spamLog = math.Log(spamPrior)
	hamLog = math.Log(hamPrior)

	spamDen := float64(m.SpamTokensTotal + m.VocabSize)
	hamDen := float64(m.HamTokensTotal + m.VocabSize)
	for _, t := range toks {
		spamLog += math.Log(float64(m.SpamTFCount[t]+1) / spamDen)
		hamLog += math.Log(float64(m.HamTFCount[t]+1) / hamDen)
	}
	label, spamProb = posteriorFromLogs(spamLog, hamLog)
	return
}

func prior(cDocs, total int) float64 {
	if total <= 0 {
		return 0.5
	}
	if cDocs <= 0 {
		return 1.0 / float64(total)
	}
	return float64(cDocs) / float64(total)
}

func posteriorFromLogs(spamLog, hamLog float64) (label string, spamProb float64) {
	label = "ham"
	if spamLog > hamLog {
		label = "spam"
	}
	mx := math.Max(spamLog, hamLog)
	es := math.Exp(spamLog - mx)
	eh := math.Exp(hamLog - mx)
	spamProb = es / (es + eh)
	return
}

func classifyBoolPaper(m *Model, text string) (label string, spamLog, hamLog, spamProb float64, tokenCount int) {
	seen := map[string]struct{}{}
	for _, t := range tokenize(text, m.MinToken) {
		seen[t] = struct{}{}
	}
	tokenCount = len(seen)

	spamLog = math.Log(prior(m.SpamDocs, m.RowsTotal))
	hamLog = math.Log(prior(m.HamDocs, m.RowsTotal))
	for t := range seen {
		pSpam := float64(1+m.SpamDocCount[t]) / float64(2+m.SpamDocs)
		pHam := float64(1+m.HamDocCount[t]) / float64(2+m.HamDocs)
		spamLog += math.Log(pSpam)
		hamLog += math.Log(pHam)
	}
	label, spamProb = posteriorFromLogs(spamLog, hamLog)
	return
}

func classifyTfPaper(m *Model, text string) (label string, spamLog, hamLog, spamProb float64, tokenCount int) {
	rawTF := map[string]int{}
	for _, t := range tokenize(text, m.MinToken) {
		rawTF[t]++
		tokenCount++
	}

	spamLog = math.Log(prior(m.SpamDocs, m.RowsTotal))
	hamLog = math.Log(prior(m.HamDocs, m.RowsTotal))

	mFeat := m.FeatureCount
	if mFeat <= 0 {
		mFeat = m.VocabSize
	}
	spamDen := float64(mFeat + m.SpamTokensTotal)
	hamDen := float64(mFeat + m.HamTokensTotal)

	weights := make(map[string]float64, len(rawTF))
	norm2 := 0.0
	totalDocs := float64(m.RowsTotal)
	for t, tf := range rawTF {
		df := m.SpamDocCount[t] + m.HamDocCount[t]
		if df <= 0 {
			continue
		}
		w := math.Log(float64(tf)+1.0) * math.Log(totalDocs/float64(df))
		weights[t] = w
		norm2 += w * w
	}
	norm := math.Sqrt(norm2)
	if norm == 0 {
		label, spamProb = posteriorFromLogs(spamLog, hamLog)
		return
	}

	for t, w := range weights {
		xij := w / norm
		pSpam := float64(1+m.SpamTFCount[t]) / spamDen
		pHam := float64(1+m.HamTFCount[t]) / hamDen
		spamLog += xij * math.Log(pSpam)
		hamLog += xij * math.Log(pHam)
	}
	label, spamProb = posteriorFromLogs(spamLog, hamLog)
	return
}

func readInput(inline string) (string, error) {
	if strings.TrimSpace(inline) != "" {
		return inline, nil
	}
	st, err := os.Stdin.Stat()
	if err != nil {
		return "", err
	}
	if (st.Mode() & os.ModeCharDevice) != 0 {
		return "", errors.New("provide --text or pipe message on stdin")
	}
	b, err := io.ReadAll(os.Stdin)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func renderCSV(r ScoreReport) {
	fmt.Printf("variant,%s\n", r.Variant)
	fmt.Printf("label,%s\n", r.Label)
	fmt.Printf("spam_prob,%.6f\n", r.SpamProb)
	fmt.Printf("ham_prob,%.6f\n", r.HamProb)
	fmt.Printf("spam_log,%.6f\n", r.SpamLog)
	fmt.Printf("ham_log,%.6f\n", r.HamLog)
	fmt.Printf("token_count,%d\n", r.TokenCount)
}

func renderPretty(r ScoreReport) {
	fmt.Println("=== Bayes Score ===")
	fmt.Printf("%-14s %s\n", "Variant", strings.ToUpper(r.Variant))
	fmt.Printf("%-14s %s\n", "Label", strings.ToUpper(r.Label))
	fmt.Printf("%-14s %.6f\n", "Spam prob", r.SpamProb)
	fmt.Printf("%-14s %.6f\n", "Ham prob", r.HamProb)
	fmt.Printf("%-14s %.6f\n", "Spam log", r.SpamLog)
	fmt.Printf("%-14s %.6f\n", "Ham log", r.HamLog)
	fmt.Printf("%-14s %d\n", "Tokens", r.TokenCount)
}

func renderJSON(r ScoreReport) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		fatal(err)
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
