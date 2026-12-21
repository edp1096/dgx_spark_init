package db

import (
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"time"
)

type Series struct {
	ID         int64  `json:"id"`
	Name       string `json:"name"`
	Goal       int    `json:"goal"`
	Collection int64  `json:"collection"`
}
type Topic struct {
	Audience      string `json:"audience,omitempty"`
	Tone          string `json:"tone,omitempty"`
	Subject       string `json:"subject,omitempty"`
	Speaker       string `json:"speaker,omitempty"`
	QueuePosition int64  `json:"queue_position,omitempty"`
	Local         bool   `json:"local,omitempty"`
	ID            int64  `json:"id"`
	Project       int64  `json:"project"`
	Title         string `json:"title"`
	Category      string `json:"category"`
	Brief         string `json:"brief"`
	Source        string `json:"source"`
	Status        string `json:"status"`
	Stage         string `json:"stage"`
	Progress      int    `json:"progress"`
	Video         string `json:"video"`
	Scheduled     string `json:"scheduled"`
	Hash          string `json:"-"`
	Document      string `json:"-"`
}

func (d *DB) initSeries() error {
	_, e := d.conn.Exec(`CREATE TABLE IF NOT EXISTS shorts_series(id INTEGER PRIMARY KEY,name TEXT UNIQUE NOT NULL,goal INTEGER NOT NULL,collection INTEGER UNIQUE NOT NULL REFERENCES knowledge_collections(id) ON DELETE RESTRICT);
 CREATE TABLE IF NOT EXISTS shorts_topics(id INTEGER PRIMARY KEY, project INTEGER NOT NULL REFERENCES shorts_series(id), title TEXT NOT NULL,category TEXT NOT NULL,brief TEXT NOT NULL,source TEXT NOT NULL,document TEXT NOT NULL REFERENCES knowledge_documents(id) ON DELETE RESTRICT, status TEXT NOT NULL DEFAULT 'unused',stage TEXT NOT NULL DEFAULT '',progress INTEGER NOT NULL DEFAULT 0,video TEXT NOT NULL DEFAULT '',scheduled TEXT NOT NULL DEFAULT '',hash TEXT NOT NULL DEFAULT '',unique(project,title),unique(project,brief));
 CREATE TABLE IF NOT EXISTS shorts_queue(position INTEGER PRIMARY KEY,topic INTEGER UNIQUE NOT NULL REFERENCES shorts_topics(id) ON DELETE CASCADE);
 CREATE TRIGGER IF NOT EXISTS shorts_dequeue AFTER UPDATE OF status ON shorts_topics
 WHEN OLD.status='queued' AND NEW.status!='queued' BEGIN DELETE FROM shorts_queue WHERE topic=OLD.id; END;
 CREATE UNIQUE INDEX IF NOT EXISTS shorts_unique_file ON shorts_topics(hash) WHERE hash!='';
 CREATE UNIQUE INDEX IF NOT EXISTS shorts_unique_video ON shorts_topics(video) WHERE video!='';`)
	return e
}
func (d *DB) SeriesList() (out []Series, err error) {
	rows, err := d.conn.Query("SELECT id,name,goal,collection FROM shorts_series ORDER BY id")
	if err != nil {
		return
	}
	defer rows.Close()
	for rows.Next() {
		var p Series
		if err = rows.Scan(&p.ID, &p.Name, &p.Goal, &p.Collection); err != nil {
			return
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

const topicCols = "id,project,title,category,brief,source,status,stage,progress,video,scheduled,hash,document,coalesce((SELECT position FROM shorts_queue WHERE topic=shorts_topics.id),0)"

func (d *DB) SeriesTopics(project int64) (out []Topic, err error) {
	rows, err := d.conn.Query("SELECT "+topicCols+" FROM shorts_topics WHERE project=? OR ?=0 ORDER BY id", project, project)
	if err != nil {
		return
	}
	defer rows.Close()
	for rows.Next() {
		var t Topic
		if err = rows.Scan(&t.ID, &t.Project, &t.Title, &t.Category, &t.Brief, &t.Source, &t.Status, &t.Stage, &t.Progress, &t.Video, &t.Scheduled, &t.Hash, &t.Document, &t.QueuePosition); err != nil {
			return
		}
		out = append(out, t)
	}
	return out, rows.Err()
}

// Persist each topic and its searchable source in the same transaction.
func (d *DB) SeriesImport(p Series, topics []Topic, docs []KnowledgeDocument, contents []string) error {
	tx, e := d.conn.Begin()
	if e != nil {
		return e
	}
	defer tx.Rollback()
	now := time.Now()
	if p.ID == 0 {
		r, e := tx.Exec("INSERT INTO knowledge_collections(name,description,created_at,updated_at) VALUES(?,?,?,?)", "쇼츠 · "+p.Name, "시리즈 전용 소재 및 출처", now, now)
		if e != nil {
			return e
		}
		p.Collection, _ = r.LastInsertId()
		r, e = tx.Exec("INSERT INTO shorts_series(name,goal,collection) VALUES(?,?,?)", p.Name, p.Goal, p.Collection)
		if e != nil {
			return e
		}
		p.ID, _ = r.LastInsertId()
	} else if e = tx.QueryRow("SELECT collection FROM shorts_series WHERE id=?", p.ID).Scan(&p.Collection); e != nil {
		return e
	}
	if len(topics) != len(docs) || len(topics) != len(contents) {
		return errors.New("missing source")
	}
	for i, t := range topics {
		doc := docs[i]
		if _, e = tx.Exec(`INSERT INTO knowledge_documents(id,collection_id,title,source_name,source_url,source_kind,mime_type,size_bytes,sha256,storage_path,status,page_count,chunk_count,created_at,updated_at) VALUES(?,?,?,?,?,'series','text/plain',?,?,?,'ready',1,1,?,?)`, doc.ID, p.Collection, t.Title, doc.SourceName, doc.SourceURL, doc.SizeBytes, doc.SHA256, doc.StoragePath, now, now); e != nil {
			return e
		}
		if _, e = tx.Exec("INSERT INTO knowledge_chunks(document_id,ordinal,page_start,page_end,heading,content,created_at) VALUES(?,0,1,1,?,?,?)", doc.ID, t.Title, contents[i], now); e != nil {
			return e
		}
		if t.Status == "" {
			t.Status = "unused"
		}
		if _, e = tx.Exec("INSERT INTO shorts_topics(project,title,category,brief,source,document,status,hash,video) VALUES(?,?,?,?,?,?,?,?,?)", p.ID, t.Title, t.Category, t.Brief, t.Source, doc.ID, t.Status, t.Hash, t.Video); e != nil {
			return fmt.Errorf("소재 중복 또는 저장 오류 %s: %w", t.Title, e)
		}
	}
	return tx.Commit()
}
func (d *DB) SeriesMove(project int64, ids []int64, from []string, to string) error {
	if len(ids) == 0 || len(from) == 0 {
		return sql.ErrNoRows
	}
	tx, e := d.conn.Begin()
	if e != nil {
		return e
	}
	defer tx.Rollback()
	for _, id := range ids {
		args := []any{to, project, id}
		for _, state := range from {
			args = append(args, state)
		}
		r, e := tx.Exec("UPDATE shorts_topics SET status=?,stage='',progress=0 WHERE project=? AND id=? AND status IN (?"+strings.Repeat(",?", len(from)-1)+")", args...)
		if e != nil {
			return e
		}
		if to == "queued" {
			if _, e = tx.Exec("INSERT INTO shorts_queue(topic) VALUES(?)", id); e != nil {
				return e
			}
		}
		n, _ := r.RowsAffected()
		if n != 1 {
			return errors.New("소재 상태가 변경되었거나 이미 사용했습니다")
		}
	}
	return tx.Commit()
}
func (d *DB) SeriesSet(t Topic, from string) error {
	r, e := d.conn.Exec("UPDATE shorts_topics SET status=?,stage=?,progress=?,hash=?,video=?,scheduled=? WHERE id=? AND project=? AND status=?", t.Status, t.Stage, t.Progress, t.Hash, t.Video, t.Scheduled, t.ID, t.Project, from)
	if e != nil {
		return e
	}
	n, _ := r.RowsAffected()
	if n != 1 {
		return sql.ErrNoRows
	}
	return nil
}
func (d *DB) SeriesRecover() error {
	tx, e := d.conn.Begin()
	if e != nil {
		return e
	}
	defer tx.Rollback()
	// Only older releases have pending topics without a saved position.
	_, e = tx.Exec(`INSERT OR IGNORE INTO shorts_queue(topic) SELECT id FROM shorts_topics WHERE status='queued' ORDER BY id;
 INSERT OR IGNORE INTO shorts_queue(position,topic) SELECT coalesce((SELECT min(position) FROM shorts_queue),1)-1,id FROM shorts_topics WHERE status='producing';
 UPDATE shorts_topics SET status='queued',stage='서버 재시작 · 재개 대기',progress=0 WHERE status='producing';
 UPDATE shorts_topics SET status='ready',stage='재개 전 예약 현황 확인' WHERE status='uploading'`)
	if e != nil {
		return e
	}
	return tx.Commit()
}
func (d *DB) SeriesPending() (bool, error) {
	var ok bool
	e := d.conn.QueryRow("SELECT EXISTS(SELECT 1 FROM shorts_topics WHERE status IN ('queued','producing'))").Scan(&ok)
	return ok, e
}
func (d *DB) SeriesNext() (t Topic, err error) {
	err = d.conn.QueryRow("SELECT project,id FROM shorts_queue JOIN shorts_topics ON topic=id WHERE status='queued' ORDER BY position LIMIT 1").Scan(&t.Project, &t.ID)
	if errors.Is(err, sql.ErrNoRows) {
		err = nil
	}
	return
}

// Move a waiting topic to the target slot, shifting only intervening entries.
func (d *DB) SeriesReorder(project, id, target int64) error {
	tx, e := d.conn.Begin()
	if e != nil {
		return e
	}
	defer tx.Rollback()
	var a, b int64
	e = tx.QueryRow(`SELECT x.position,y.position FROM shorts_queue x JOIN shorts_topics t ON t.id=x.topic CROSS JOIN shorts_queue y WHERE t.project=? AND x.topic=? AND y.topic=?`, project, id, target).Scan(&a, &b)
	if errors.Is(e, sql.ErrNoRows) {
		return errors.New("대기열이 변경되었습니다. 순서를 다시 확인하세요")
	}
	if e != nil {
		return e
	}
	rows, e := tx.Query("SELECT position,topic FROM shorts_queue WHERE position BETWEEN ? AND ? ORDER BY position", min(a, b), max(a, b))
	if e != nil {
		return e
	}
	defer rows.Close()
	var slots, ids []int64
	for rows.Next() {
		var pos, item int64
		if e = rows.Scan(&pos, &item); e != nil {
			return e
		}
		slots = append(slots, pos)
		if item != id {
			ids = append(ids, item)
		}
	}
	if e = rows.Err(); e != nil {
		return e
	}
	if a < b {
		ids = append(ids, id)
	} else {
		ids = append([]int64{id}, ids...)
	}
	if _, e = tx.Exec("DELETE FROM shorts_queue WHERE position BETWEEN ? AND ?", min(a, b), max(a, b)); e != nil {
		return e
	}
	for i, pos := range slots {
		if _, e = tx.Exec("INSERT INTO shorts_queue(position,topic) VALUES(?,?)", pos, ids[i]); e != nil {
			return e
		}
	}
	return tx.Commit()
}
func (d *DB) SeriesContent(t Topic) (string, error) {
	var text string
	err := d.conn.QueryRow("SELECT c.content FROM knowledge_chunks c JOIN knowledge_documents d ON c.document_id=d.id JOIN shorts_series s ON s.collection=d.collection_id WHERE s.id=? AND d.id=? AND c.ordinal=0 AND d.status='ready'", t.Project, t.Document).Scan(&text)
	return text, err
}
