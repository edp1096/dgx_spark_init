package db

import (
	"encoding/json"
	"fmt"
	"time"
)

type ExtractionJob struct {
	LinkedAttachment *Attachment `json:"linked_attachment,omitempty"`
	ArtifactsReady   bool        `json:"artifacts_ready"`
	ID               string      `json:"id"`
	Session          string      `json:"session_id"`
	Attachment       string      `json:"attachment_id"`
	Owner            string      `json:"owner"`
	Endpoint         string      `json:"endpoint"`
	Status           string      `json:"status"`
	Language         string      `json:"language"`
	Source           string      `json:"source_id,omitempty"`
	NextKind         string      `json:"next_kind,omitempty"`
	Instructions     string      `json:"instructions,omitempty"`
	Effort           string      `json:"effort,omitempty"`
	Format           string      `json:"format,omitempty"`
	DocumentRun      string      `json:"document_run_id,omitempty"`
	Completed        int         `json:"completed_pages"`
	Total            int         `json:"total_pages"`
	Error            string      `json:"error,omitempty"`
	Updated          string      `json:"updated"`
}

func (d *DB) CreateExtraction(job *ExtractionJob) error {
	job.Updated = time.Now().UTC().Format(time.RFC3339Nano)
	raw, e := json.Marshal(job)
	if e != nil {
		return e
	}
	_, e = d.conn.Exec(`INSERT INTO extraction_jobs(id,session_id,status,data) VALUES(?,?,?,?)`, job.ID, job.Session, job.Status, string(raw))
	return e
}
func (d *DB) SaveExtraction(job *ExtractionJob) error {
	job.Updated = time.Now().UTC().Format(time.RFC3339Nano)
	raw, e := json.Marshal(job)
	if e != nil {
		return e
	}
	result, e := d.conn.Exec(`UPDATE extraction_jobs SET status=?,data=? WHERE id=? AND session_id=?`, job.Status, string(raw), job.ID, job.Session)
	if e == nil {
		n, _ := result.RowsAffected()
		if n != 1 {
			return fmt.Errorf("extraction job not found")
		}
	}
	return e
}
func (d *DB) Extraction(session, id string) (ExtractionJob, error) {
	var job ExtractionJob
	var raw string
	e := d.conn.QueryRow(`SELECT data FROM extraction_jobs WHERE id=? AND session_id=?`, id, session).Scan(&raw)
	if e == nil {
		e = json.Unmarshal([]byte(raw), &job)
	}
	return job, e
}
func (d *DB) Extractions(session string, pending bool) ([]ExtractionJob, error) {
	query := `SELECT data FROM extraction_jobs WHERE (?='' OR session_id=?)`
	if pending {
		query += ` AND status IN ('uploading','running','importing')`
	}
	query += ` ORDER BY rowid DESC LIMIT 128`
	rows, e := d.conn.Query(query, session, session)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := []ExtractionJob{}
	for rows.Next() {
		var raw string
		var job ExtractionJob
		if e = rows.Scan(&raw); e != nil {
			return nil, e
		}
		if e = json.Unmarshal([]byte(raw), &job); e != nil {
			return nil, e
		}
		out = append(out, job)
	}
	return out, rows.Err()
}
