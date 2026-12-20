// Deterministic comparison of dated, monetary, percentage and plain numeric
// facts in Korean/English source and translation. No model or dependencies.

const NUM = String.raw`(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?`;
const MONTH = String.raw`(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?`;
const MONTHS = {jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12};
const DAYS = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
// Only block ASCII word characters: Korean may attach particles/numbers directly ("제1회", "총액1,000원").
const START = String.raw`(?<![A-Za-z0-9])`;

const pad = (value, width = 2) => String(value).padStart(width, '0');
const monthNumber = name => MONTHS[name.slice(0, 3).toLowerCase()];

function canonicalNumber(raw) {
  let digits = raw.replace(/,/g, '');
  let sign = '';
  if (digits[0] === '-' || digits[0] === '+') {
    if (digits[0] === '-') sign = '-';
    digits = digits.slice(1);
  }
  let [whole, fraction = ''] = digits.split('.');
  whole = whole.replace(/^0+(?=\d)/, '');
  fraction = fraction.replace(/0+$/, '');
  if (whole === '0' && !fraction) return '0';
  return sign + whole + (fraction ? `.${fraction}` : '');
}

function fullDate(year, month, day) {
  year = Number(year); month = Number(month); day = Number(day);
  if (year < 1 || year > 9999 || month < 1 || month > 12) return null;
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  if (day < 1 || day > (month === 2 && leap ? 29 : DAYS[month])) return null;
  return `date:${pad(year, 4)}-${pad(month)}-${pad(day)}`;
}

function yearMonth(year, month) {
  year = Number(year); month = Number(month);
  if (year < 1 || year > 9999 || month < 1 || month > 12) return null;
  return `date:${pad(year, 4)}-${pad(month)}`;
}

function monthDay(month, day) {
  month = Number(month); day = Number(day);
  if (month < 1 || month > 12 || day < 1 || day > (month === 2 ? 29 : DAYS[month])) return null;
  return `date:${pad(month)}-${pad(day)}`;
}

const CURRENCIES = {
  '₩': 'KRW', '￦': 'KRW', krw: 'KRW', won: 'KRW', '원': 'KRW',
  '$': 'USD', 'us$': 'USD', usd: 'USD', dollar: 'USD', dollars: 'USD', '달러': 'USD',
  '€': 'EUR', eur: 'EUR', euro: 'EUR', euros: 'EUR', '유로': 'EUR',
  '£': 'GBP', gbp: 'GBP', pound: 'GBP', pounds: 'GBP', '파운드': 'GBP',
  '¥': 'JPY', '￥': 'JPY', jpy: 'JPY', yen: 'JPY', '엔': 'JPY',
  cny: 'CNY', rmb: 'CNY', yuan: 'CNY', renminbi: 'CNY', '위안': 'CNY',
  aud: 'AUD', 'a$': 'AUD', cad: 'CAD', 'ca$': 'CAD', 'c$': 'CAD', chf: 'CHF',
  hkd: 'HKD', 'hk$': 'HKD', sgd: 'SGD', 's$': 'SGD', nzd: 'NZD', 'nz$': 'NZD', brl: 'BRL', 'r$': 'BRL',
};
const currency = raw => CURRENCIES[raw.toLowerCase()];
const ALPHA_CURRENCY = 'KRW|USD|EUR|GBP|JPY|CNY|RMB|AUD|CAD|CHF|HKD|SGD|NZD|BRL|dollars?|euros?|pounds?|won|yen|yuan|renminbi';

function extract(input) {
  const state = {
    text: input.normalize('NFKC').replace(/[\u200B-\u200D\uFEFF]/g, '').replace(/[\u2212\uFE63]/g, '-'),
    tokens: [],
  };

  // Replace each recognized fact with NULs so its digits are not read again lower down.
  function match(re, handler) {
    state.text = state.text.replace(re, (...match) => {
      const token = handler(match);
      if (token == null) return match[0];
      state.tokens.push(token);
      return '\0'.repeat(match[0].length);
    });
  }

  // Full dates: Korean, year-first numeric, English month name first/day first.
  const koreanDate = new RegExp(`${START}(\\d{4})\\s*년\\s*(\\d{1,2})\\s*월\\s*(\\d{1,2})\\s*일`, 'gu');
  match(koreanDate, m => fullDate(m[1], m[2], m[3]));

  const yearFirst = new RegExp(`${START}(\\d{4})\\s*[-./]\\s*(\\d{1,2})\\s*[-./]\\s*(\\d{1,2})(?!\\d)`, 'gu');
  match(yearFirst, m => fullDate(m[1], m[2], m[3]));

  const monthFirst = new RegExp(`${START}(${MONTH})\\s+(\\d{1,2})(?:st|nd|rd|th)?(?:\\s*,\\s*|\\s+)(\\d{4})(?!\\d)`, 'giu');
  match(monthFirst, m => fullDate(m[3], monthNumber(m[1]), m[2]));

  const dayFirst = new RegExp(`${START}(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:of\\s+)?(${MONTH})(?:\\s*,\\s*|\\s+)(\\d{4})(?!\\d)`, 'giu');
  match(dayFirst, m => fullDate(m[3], monthNumber(m[2]), m[1]));

  // Month/day/year (US style); day/month/year when the first field is not a month.
  const monthDayYear = new RegExp(`${START}(\\d{1,2})\\s*([/-])\\s*(\\d{1,2})\\s*\\2\\s*(\\d{4})(?!\\d)`, 'gu');
  match(monthDayYear, m => Number(m[1]) > 12
    ? fullDate(m[4], m[3], m[1])
    : fullDate(m[4], m[1], m[3]));

  // Year-month forms ("2025년 3월", "March 2025", "2025-03").
  const koreanYearMonth = new RegExp(`${START}(\\d{4})\\s*년\\s*(\\d{1,2})\\s*월`, 'gu');
  match(koreanYearMonth, m => yearMonth(m[1], m[2]));

  const numericYearMonth = new RegExp(`${START}(\\d{4})\\s*[-/]\\s*(\\d{1,2})(?!\\d)`, 'gu');
  match(numericYearMonth, m => yearMonth(m[1], m[2]));

  const monthYear = new RegExp(`${START}(${MONTH})\\s+(\\d{4})(?!\\d)`, 'giu');
  match(monthYear, m => yearMonth(m[2], monthNumber(m[1])));

  // Month-day forms without a year ("3월 12일", "March 12", "12th of March").
  const koreanMonthDay = new RegExp(`${START}(\\d{1,2})\\s*월\\s*(\\d{1,2})\\s*일`, 'gu');
  match(koreanMonthDay, m => monthDay(m[1], m[2]));

  const monthDayOnly = new RegExp(`${START}(${MONTH})\\s+(\\d{1,2})(?:st|nd|rd|th)?(?!\\d)`, 'giu');
  match(monthDayOnly, m => monthDay(monthNumber(m[1]), m[2]));

  const dayMonthOnly = new RegExp(`${START}(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:of\\s+)?(${MONTH})(?![A-Za-z0-9])`, 'giu');
  match(dayMonthOnly, m => monthDay(monthNumber(m[2]), m[1]));

  // Currency before the amount ($1,000, US$1,000, KRW 1,000, 원...).
  const prefixMoney = new RegExp(
    `${START}([+-]?)(US\\$|A\\$|CA\\$|C\\$|NZ\\$|HK\\$|S\\$|R\\$|₩|￦|\\$|€|£|¥|￥|KRW|USD|EUR|GBP|JPY|CNY|RMB|AUD|CAD|CHF|HKD|SGD|NZD|BRL)\\s*([+-]?)(${NUM})(?!\\d)`,
    'giu',
  );
  match(prefixMoney, m => `money:${currency(m[2])}:${canonicalNumber((m[1] === '-' || m[3] === '-' ? '-' : '') + m[4])}`);

  // Currency after the amount (1,000원, 1,000 won, 1,000달러, 1,000 USD...).
  const suffixMoney = new RegExp(
    `${START}([+-]?)(${NUM})\\s*(원|달러|유로|파운드|엔|위안|₩|￦|\\$|€|£|¥|￥|(?:${ALPHA_CURRENCY})(?![A-Za-z0-9]))`,
    'giu',
  );
  match(suffixMoney, m => `money:${currency(m[3])}:${canonicalNumber(m[1] + m[2])}`);

  // Percentages before plain numbers so 50% cannot degrade into 50.
  const percent = new RegExp(`${START}([+-]?)(${NUM})\\s*(?:%|per\\s*cent(?![A-Za-z0-9])|퍼센트|프로)`, 'giu');
  match(percent, m => `percent:${canonicalNumber(m[1] + m[2])}`);

  const number = new RegExp(`([+-]?)(${NUM})(?!\\d)`, 'gu');
  match(number, m => `number:${canonicalNumber(m[1] + m[2])}`);

  return state.tokens;
}

function count(tokens) {
  const result = new Map();
  for (const token of tokens) result.set(token, (result.get(token) ?? 0) + 1);
  return result;
}

export function assertSameNumbers(before, after) {
  if (typeof before !== 'string' || typeof after !== 'string') {
    throw new TypeError('assertSameNumbers expects two strings');
  }
  const left = count(extract(before));
  const right = count(extract(after));
  const missing = [];
  const added = [];
  for (const [token, n] of left) {
    for (let i = right.get(token) ?? 0; i < n; i++) missing.push(token);
  }
  for (const [token, n] of right) {
    for (let i = left.get(token) ?? 0; i < n; i++) added.push(token);
  }
  if (missing.length || added.length) {
    const details = [
      missing.length ? `missing: ${missing.join(', ')}` : '',
      added.length ? `added: ${added.join(', ')}` : '',
    ].filter(Boolean).join('; ');
    throw new Error(`Numbers differ in translation (${details})`);
  }
}
