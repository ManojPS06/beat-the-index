# Where these files come from

**nifty50.csv**: who was in the Nifty 50 on each date. Reduced from [marketcalls/india-index-pit-universe](https://github.com/marketcalls/india-index-pit-universe), which rebuilds the lists from NSE press releases. Tickers are today's Yahoo tickers. Left out: the second Tata Motors share class (DVR) and the temporary zero-price entries used during demergers. Checked against [aditya-jha/nse-historical-membership](https://github.com/aditya-jha/nse-historical-membership): both lists agreed on every date compared (four per year, February 2017 to May 2026).

**hdfc_prices.csv**: daily prices of HDFC Ltd, which merged into HDFC Bank in July 2023 and is no longer on Yahoo. Taken from an earlier version of [BennyThadikaran/eod2_data](https://github.com/BennyThadikaran/eod2_data), which collects NSE's daily price files. These prices do not include dividends.

This is not official NSE data.

## Licence of india-index-pit-universe

MIT License

Copyright (c) 2026 Marketcalls

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
